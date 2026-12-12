"""CodecOPSD reference-row LoRA for ComfyUI's native MiniMax H3, without block replacement.

CodecOPSD (Wang et al., arXiv 2611.31184; weights HikariDawn/CodecOPSD-H3-Ref2VA) trains a LoRA that acts ONLY on the
reference (condition) tokens of the DiT -- pictures and reference videos -- so the model copes with a reference whose
predictable tokens were dropped. A stock LoRA loader would change every row.

The official ComfyUI node replaces all 50 blocks (patches_replace "dit"), which TARA-H3 refuses (it only accepts
sol-attn block hooks). This module adds the same update on the same rows by wrapping the four Linear layers of each
block instead (object patches on qkv_proj / out_proj forward and on MLP.forward), so blocks, attention overrides and
token-drop layouts of other packs stay as they are:

    qkv_proj : out[ref, j*inner:(j+1)*inner] += B_j(A_j(x[ref])) * s       j = q, k, v
    out_proj : out[ref] += B(A(x[ref])) * s
    fc1      : h1[ref]  += B'(A(x[ref])) * s      B' = B with its halves swapped (diffusers [value; gate] -> ComfyUI
                                                  fc1 [gate; value])
    fc2      : out[ref] += B(A(silu(gate) * value)) * s     gate, value = h1[ref] halves (fc2 runs in a fused kernel)

"ref" = the rows of the layout segments of kind "ref_img" as the blocks see them (after any token drop). They are
published per forward by a wrapper around MiniMaxH3Model._run_blocks.

ComfyUI #18298 (2026-12-09) runs each block's MLP on the sequence in two halves above 8192 rows. The MLP wrapper
therefore accepts the rows in consecutive pieces and moves the reference spans into each piece; on an older core
(one call with every row) it does what it always did.

The pruning itself is NOT done here: use it with a token drop (TARA-H3 reference_token_drop / Reference Token Drop).
"""

import contextvars
import logging
import os

import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.model_patcher
import comfy.ops

MARKER = "h3_codecopsd_refrow_lora"
QKV = (("attn.to_q", "q_up"), ("attn.to_k", "k_up"), ("attn.to_v", "v_up"))
PAIRS = {"attn.to_out.0": ("out_down", "out_up"), "ff.net.0.proj": ("fc1_down", "fc1_up"),
         "ff.net.2": ("fc2_down", "fc2_up")}

# (owner state, spans, rows of the sequence) of the _run_blocks call in progress; None outside one
_ACTIVE = contextvars.ContextVar("h3_codecopsd_refrow_active", default=None)


class RefRowLoRA(torch.nn.Module):
    """The LoRA factors as cast-aware bf16 Linear layers, so ComfyUI's model management can load / offload them
    with the DiT (its ModelPatcher rides in the model's additional models)."""

    def __init__(self, shapes, meta):
        super().__init__()
        ops = comfy.ops.manual_cast
        device = comfy.model_management.unet_offload_device()
        self.blocks = torch.nn.ModuleList()
        for layer_shapes in shapes:
            d = torch.nn.ModuleDict()
            for name, (out_f, in_f) in layer_shapes.items():
                d[name] = ops.Linear(in_f, out_f, bias=False, device=device, dtype=torch.bfloat16)
            self.blocks.append(d)
        self.meta = meta  # per block: {"qkv": [(slice j, up name, rank)], "out_down": True, ...}

    @classmethod
    def from_state_dict(cls, state_dict, num_blocks):
        shapes, meta, sd, used = [], [], {}, set()
        for i in range(num_blocks):
            w, m = {}, {}

            def get(t):
                ka, kb = (f"transformer_blocks.{i}.{t}.lora_{x}.weight" for x in "AB")
                if ka not in state_dict:
                    return None, None
                used.update((ka, kb))
                return state_dict[ka].to(torch.bfloat16), state_dict[kb].to(torch.bfloat16)

            present = [(j, up, *get(t)) for j, (t, up) in enumerate(QKV)]
            present = [x for x in present if x[2] is not None]
            if present:
                ranks = {a.shape[0] for _, _, a, _ in present}
                w["qkv_down"] = torch.cat([a for _, _, a, _ in present], 0)
                m["qkv"] = []
                for j, up, a, b in present:
                    w[up] = b
                    m["qkv"].append((j, up, a.shape[0]))
                m["rank"] = ranks
            for t, (down, up) in PAIRS.items():
                a, b = get(t)
                if a is None:
                    continue
                if t == "ff.net.0.proj":  # diffusers [value; gate] -> ComfyUI fc1 [gate; value]
                    half = b.shape[0] // 2
                    b = torch.cat([b[half:], b[:half]], 0)
                w[down], w[up] = a, b
                m[down] = a.shape[0]
            shapes.append({k: tuple(v.shape) for k, v in w.items()})
            meta.append(m)
            sd.update({f"blocks.{i}.{k}.weight": v.contiguous() for k, v in w.items()})
        unused = set(state_dict) - used
        if unused:
            raise ValueError(f"not a CodecOPSD H3 Ref2VA LoRA: {len(unused)} unexpected tensors, e.g. {sorted(unused)[0]}")
        if not used:
            raise ValueError("not a CodecOPSD H3 Ref2VA LoRA: no transformer_blocks.N.<layer>.lora_A/B tensors")
        return cls(shapes, meta), sd

    def bytes(self):
        return sum(p.numel() * p.element_size() for p in self.parameters())


APPLY_TO = ["all references (as trained)", "reference videos only", "reference pictures only"]


def ref_spans(layout, apply_to=APPLY_TO[0]):
    """Contiguous (start, stop) row spans of the reference picture / video rows of a packed layout.

    `apply_to` narrows them to the reference videos or to the pictures. Both are "ref_img" segments; a picture sits
    at one time position, a video (also a token-dropped one) spans several."""
    spans = []
    for a, b, kind in layout.segments:
        if kind != "ref_img" or b <= a:
            continue
        if apply_to != APPLY_TO[0]:
            is_video = bool((layout.position_ids[a:b, 0] != layout.position_ids[a, 0]).any())
            if is_video != (apply_to == APPLY_TO[1]):
                continue
        if spans and spans[-1][1] == a:
            spans[-1] = (spans[-1][0], b)
        else:
            spans.append((a, b))
    return tuple(spans)


class State:
    """One node application: the LoRA, its scale and a per-forward counter of the layers it reached."""

    def __init__(self, lora, alpha, strength, name, apply_to=APPLY_TO[0]):
        self.lora, self.alpha, self.strength, self.name = lora, float(alpha), float(strength), name
        self.apply_to = apply_to
        self.span_cache = {}
        self.hits = 0
        self.mlp_rows = {}  # block index -> rows of the sequence its MLP has had so far (core runs it in pieces)
        self.logged = set()

    def scale(self, rank):
        return self.strength * self.alpha / rank


def _spans(state):
    active = _ACTIVE.get()
    if active is None or active[0] is not state:
        return ()
    return active[1]


def run_blocks_wrapper(original, state, expected_hits):
    def run_blocks(h, t_emb, mod_segments, layout, transformer_options):
        spans = state.span_cache.get(id(layout))
        if spans is None or spans[0] is not layout:
            if len(state.span_cache) > 64:
                state.span_cache.clear()
            spans = state.span_cache[id(layout)] = (layout, ref_spans(layout, state.apply_to))
        spans = spans[1]
        token = _ACTIVE.set((state, spans, int(h.shape[0])))
        state.hits = 0
        state.mlp_rows = {}
        try:
            out = original(h, t_emb, mod_segments, layout, transformer_options)
        finally:
            _ACTIVE.reset(token)
        if spans and state.hits != expected_hits:
            # a block replacement of another pack ran its own copy of the layers (the LoRA did not act), or the
            # layers were called in pieces this module does not follow
            raise RuntimeError(f"CodecOPSD ref-row LoRA reached {state.hits} of {expected_hits} layers. Another node "
                               "replaces the H3 blocks or their Linear layers; remove it or this LoRA.")
        key = (int(layout.seq_len), spans)
        if key not in state.logged:
            if len(state.logged) > 64:
                state.logged.clear()
            state.logged.add(key)
            rows = sum(b - a for a, b in spans)
            print(f"[CodecOPSD ref-row LoRA] {state.name} x{state.strength:g}, {state.apply_to}: {rows} reference rows "
                  f"in {len(spans)} span(s) of {int(layout.seq_len)} packed rows"
                  + ("" if spans else " (nothing to adapt)"), flush=True)
        return out
    return run_blocks


def qkv_wrapper(original, state, index, inner):
    lw, lm = state.lora.blocks[index], state.lora.meta[index]

    def forward(x, *args, **kwargs):
        out = original(x, *args, **kwargs)
        spans = _spans(state)
        if spans:
            for a, b in spans:
                d = lw["qkv_down"](x[a:b])
                off = 0
                for j, up, r in lm["qkv"]:
                    out[a:b, j * inner:(j + 1) * inner] += lw[up](d[:, off:off + r]).mul_(state.scale(r))
                    off += r
            state.hits += 1
        return out
    return forward


def out_wrapper(original, state, index):
    lw, lm = state.lora.blocks[index], state.lora.meta[index]

    def forward(x, *args, **kwargs):
        out = original(x, *args, **kwargs)
        spans = _spans(state)
        if spans:
            s = state.scale(lm["out_down"])
            for a, b in spans:
                out[a:b] += lw["out_up"](lw["out_down"](x[a:b])).mul_(s)
            state.hits += 1
        return out
    return forward


def mlp_wrapper(mlp, original, state, index):
    lw, lm = state.lora.blocks[index], state.lora.meta[index]

    def forward(x):
        spans = _spans(state)
        if not spans:
            return original(x)
        rows, total = int(x.shape[0]), _ACTIVE.get()[2]
        done = rows == total
        if not done:
            # a piece of the sequence (ComfyUI >= #18298 halves the MLP input above 8192 rows): the pieces come in
            # order, so the rows this block's MLP already had are where this piece starts
            start = state.mlp_rows.get(index, 0)
            if start + rows > total:
                raise RuntimeError(f"CodecOPSD ref-row LoRA: the MLP of block {index} was given rows {start}-"
                                   f"{start + rows} of a {total}-row sequence. This ComfyUI runs the H3 MLP in a way "
                                   "codecopsd_refrow.py (mlp_wrapper) does not know; update the node.")
            done = start + rows == total
            state.mlp_rows[index] = 0 if done else start + rows
            spans = tuple((max(a - start, 0), min(b - start, rows)) for a, b in spans if a < start + rows and b > start)
            if not spans:  # no reference row in this piece
                state.hits += done
                return original(x)
        # MiniMax H3 MLP.forward (comfy/ldm/minimax/model.py): linear_input_act(fc2, fc1(x), "swiglu"). fc2 runs in a
        # fused kernel that may not call fc2.forward, so its update is added here from the reference rows' SwiGLU.
        h1 = mlp.fc1(x)
        if "fc1_down" in lm:
            s = state.scale(lm["fc1_down"])
            for a, b in spans:
                h1[a:b] += lw["fc1_up"](lw["fc1_down"](x[a:b])).mul_(s)
        acts = []
        if "fc2_down" in lm:
            for a, b in spans:
                gate, value = h1[a:b].chunk(2, dim=-1)
                acts.append(F.silu(gate).mul_(value))
        out = comfy.ops.linear_input_act(mlp.fc2, h1, "swiglu")
        if acts:
            s = state.scale(lm["fc2_down"])
            for (a, b), act in zip(spans, acts):
                out[a:b] += lw["fc2_up"](lw["fc2_down"](act)).mul_(s)
        state.hits += done  # one per block, when its last piece is through
        return out
    return forward


def check_mlp_source():
    """The MLP wrapper re-states core's one-line MLP.forward; refuse to run on a core where that line changed."""
    import inspect
    import comfy.ldm.minimax.model as mm
    try:
        src = inspect.getsource(mm.MLP.forward)
    except (OSError, TypeError):
        return
    body = "".join(src.split())
    if 'returncomfy.ops.linear_input_act(self.fc2,self.fc1(x),"swiglu")' not in body:
        raise RuntimeError("ComfyUI's MiniMax H3 MLP.forward changed; update codecopsd_refrow.py "
                           "(mlp_wrapper) to match before using the CodecOPSD ref-row LoRA.")


_CACHE = {}


def load_lora(path, num_blocks):
    """(RefRowLoRA, its ModelPatcher, alpha), one file kept in memory."""
    from safetensors import safe_open
    from safetensors.torch import load_file
    key = (os.path.realpath(path), os.path.getmtime(path), num_blocks)
    if key not in _CACHE:
        with safe_open(path, framework="pt") as f:
            meta = f.metadata() or {}
        try:
            alpha = float(meta["lora_alpha"])
        except (KeyError, ValueError):
            raise ValueError(f"{os.path.basename(path)}: no lora_alpha in its metadata (not a CodecOPSD LoRA)") from None
        module, sd = RefRowLoRA.from_state_dict(load_file(path), num_blocks)
        patcher = comfy.model_patcher.CoreModelPatcher(
            module, load_device=comfy.model_management.get_torch_device(),
            offload_device=comfy.model_management.unet_offload_device())
        # as the official CodecOPSD pack: with the dynamic-VRAM patcher the tensors are assigned, not copied
        module.load_state_dict(sd, assign=patcher.is_dynamic())
        _CACHE.clear()
        _CACHE[key] = (module, patcher, alpha, meta)
    return _CACHE[key]


def apply(model, lora, lora_patcher, alpha, strength, name="CodecOPSD", apply_to=APPLY_TO[0]):
    """MODEL -> MODEL with the ref-row LoRA installed (strength 0 = the input model, untouched)."""
    if strength == 0:
        return model
    net = model.get_model_object("diffusion_model")
    if type(net).__name__ != "MiniMaxH3Model" or not hasattr(net, "blocks"):
        raise ValueError("The CodecOPSD ref-row LoRA needs a native ComfyUI MiniMax H3 (Ref2VA) model.")
    if len(net.blocks) != len(lora.blocks):
        raise ValueError(f"The LoRA has {len(lora.blocks)} blocks, the model {len(net.blocks)}.")
    if model.model_options.get(MARKER):
        raise ValueError("Use only one CodecOPSD ref-row LoRA node per model path.")
    if model.model_options.get("transformer_options", {}).get("patches_replace", {}).get("dit"):
        logging.warning("[CodecOPSD ref-row LoRA] this model has block replacement patches; if they run their own "
                        "copy of the block layers the LoRA cannot act and the run stops with an error.")
    if apply_to not in APPLY_TO:
        raise ValueError(f"apply_to must be one of {APPLY_TO}")
    check_mlp_source()
    m = model.clone()
    state = State(lora, alpha, strength, name, apply_to)
    root = "diffusion_model.blocks"
    expected = 0
    for i, block in enumerate(net.blocks):
        lm = lora.meta[i]
        if "qkv" in lm:
            inner = block.attn.heads * block.attn.head_dim
            qkv = block.attn.qkv_proj
            down = lora.blocks[i]["qkv_down"]
            if down.in_features != qkv.in_features or any(lora.blocks[i][up].out_features != inner for _, up, _ in lm["qkv"]):
                raise ValueError(f"The LoRA does not fit block {i} attention (qkv) of this model.")
            key = f"{root}.{i}.attn.qkv_proj.forward"
            m.add_object_patch(key, qkv_wrapper(m.get_model_object(key), state, i, inner))
            expected += 1
        if "out_down" in lm:
            key = f"{root}.{i}.attn.out_proj.forward"
            m.add_object_patch(key, out_wrapper(m.get_model_object(key), state, i))
            expected += 1
        if "fc1_down" in lm or "fc2_down" in lm:
            key = f"{root}.{i}.mlp.forward"
            m.add_object_patch(key, mlp_wrapper(block.mlp, m.get_model_object(key), state, i))
            expected += 1
    key = "diffusion_model._run_blocks"
    m.add_object_patch(key, run_blocks_wrapper(m.get_model_object(key), state, expected))
    m.set_additional_models(MARKER, [lora_patcher])
    m.model_options[MARKER] = dict(name=name, strength=float(strength), apply_to=apply_to)
    return m
