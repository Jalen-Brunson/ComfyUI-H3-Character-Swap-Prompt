"""CPU checks of the CodecOPSD ref-row LoRA on a tiny native MiniMax H3 (no GPU, no model files).

Run it from the pack folder inside ComfyUI/custom_nodes:

    python3 tests/test_codecopsd_refrow.py
    # also compare with the authors' block replacement (a checkout of github.com/Kiteretsu77/CodecOPSD):
    CODECOPSD_OFFICIAL=/path/to/CodecOPSD/comfyui python3 tests/test_codecopsd_refrow.py
    # against another ComfyUI checkout than the one this pack sits in (e.g. a newer core):
    COMFYUI_PATH=/path/to/ComfyUI python3 tests/test_codecopsd_refrow.py
"""
import copy
import importlib
import os
import sys
import types
from pathlib import Path

PACK = Path(__file__).resolve().parents[1]
COMFY = Path(os.environ.get("COMFYUI_PATH") or PACK.parents[1])
sys.path.insert(0, str(COMFY))
sys.argv = sys.argv[:1] + ["--cpu"]

import comfy.options  # noqa: E402

comfy.options.enable_args_parsing()  # without this ComfyUI ignores --cpu and opens the GPU

import torch  # noqa: E402

import comfy.ldm.minimax.model as mm  # noqa: E402
import comfy.model_patcher  # noqa: E402
import comfy.ops  # noqa: E402

spec = importlib.util.spec_from_file_location("h3_codecopsd_refrow", PACK / "codecopsd_refrow.py")
refrow = importlib.util.module_from_spec(spec)
spec.loader.exec_module(refrow)

HIDDEN, HEADS, HEAD_DIM, FFN, BLOCKS, RANK = 32, 2, 16, 48, 3, 4
INNER = HEADS * HEAD_DIM
CHECKS = []


def check(name, ok, detail=""):
    CHECKS.append((name, bool(ok)))
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)


def tiny_net(seed=0):
    net = mm.MiniMaxH3Model(hidden_size=HIDDEN, num_layers=BLOCKS, token_refiner_num_layers=1,
                            num_attention_heads=HEADS, attention_head_dim=HEAD_DIM, ffn_hidden_size=FFN,
                            latents_dim=4, audio_latents_dim=3, text_dim=HIDDEN, timestep_input_dim=8,
                            time_embed_hidden_size=8, time_embed_dim=8, rope_inv_freq_len=2,
                            dtype=torch.float32, device="cpu", operations=comfy.ops.manual_cast).eval()
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in net.named_parameters():
            if "norm" in name and p.ndim == 1:
                p.copy_(torch.rand(p.shape, generator=g) * 0.5 + 0.75)
            else:
                p.copy_(torch.randn(p.shape, generator=g) * 0.15)
        for name, b in net.named_buffers():
            b.copy_(torch.rand(b.shape, generator=g) * 0.5 + 0.1)
    return net.requires_grad_(False)


class Wrap(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.diffusion_model = net


def patcher_for(net):
    return comfy.model_patcher.ModelPatcher(Wrap(net), torch.device("cpu"), torch.device("cpu"))


def lora_state(seed=1, last_block_kv_only=True):
    """A CodecOPSD-layout state dict (diffusers names); like the published file, the last block has to_k / to_v only."""
    g = torch.Generator().manual_seed(seed)
    sd = {}
    shapes = {"attn.to_q": (INNER, HIDDEN), "attn.to_k": (INNER, HIDDEN), "attn.to_v": (INNER, HIDDEN),
              "attn.to_out.0": (HIDDEN, INNER), "ff.net.0.proj": (2 * FFN, HIDDEN), "ff.net.2": (HIDDEN, FFN)}
    for i in range(BLOCKS):
        for t, (out_f, in_f) in shapes.items():
            if last_block_kv_only and i == BLOCKS - 1 and t not in ("attn.to_k", "attn.to_v"):
                continue
            # bf16-representable values: the node stores the factors in bf16, the merged reference below in float32
            sd[f"transformer_blocks.{i}.{t}.lora_A.weight"] = (torch.randn(RANK, in_f, generator=g) * 0.3).bfloat16().float()
            sd[f"transformer_blocks.{i}.{t}.lora_B.weight"] = (torch.randn(out_f, RANK, generator=g) * 0.3).bfloat16().float()
    return sd


def inputs(seed=2):
    g = torch.Generator().manual_seed(seed)
    video = torch.randn(1, 4, 2, 4, 4, generator=g)
    audio = torch.randn(1, 3, 2, 3, generator=g)
    context = torch.randn(1, 5, HIDDEN, generator=g)
    refs = [dict(kind="image", latent_h=4, latent_w=4), dict(kind="audio", ref_audio_t=2),
            dict(kind="video", latent_t=2, latent_h=4, latent_w=4, ref_audio_t=0)]
    payload = dict(refs=refs,
                   cond_video_latents=[torch.randn(1, 4, 1, 4, 4, generator=g), torch.randn(1, 4, 2, 4, 4, generator=g)],
                   cond_audio_latents=[torch.randn(1, 3, 2, 2, generator=g)])
    return video, audio, context, payload


def run(net, options=None, payload_edit=None):
    video, audio, context, payload = inputs()
    if payload_edit:
        payload = payload_edit(payload)
    with torch.no_grad():
        v, a = net.forward([video.clone(), audio.clone()], torch.tensor([700.0]), context.clone(),
                           transformer_options=dict(options or {}), minimax_payload=payload)
    return torch.cat([v.flatten(), a.flatten()])


def build(sd, strength=1.0, alpha=float(RANK)):
    module, weights = refrow.RefRowLoRA.from_state_dict(sd, BLOCKS)
    module.load_state_dict(weights)
    module.float()  # exact comparisons in float32 (the node keeps bf16)
    return module.requires_grad_(False), alpha


def merged_net(net, sd, strength, alpha):
    """The LoRA merged into every row's weights: what the ref-row LoRA must equal when every row is a reference row."""
    m = copy.deepcopy(net)
    s = strength * alpha / RANK
    with torch.no_grad():
        for i, block in enumerate(m.blocks):
            def delta(t):
                a = sd.get(f"transformer_blocks.{i}.{t}.lora_A.weight")
                return None if a is None else s * (sd[f"transformer_blocks.{i}.{t}.lora_B.weight"] @ a)
            for j, t in enumerate(("attn.to_q", "attn.to_k", "attn.to_v")):
                d = delta(t)
                if d is not None:
                    block.attn.qkv_proj.weight[j * INNER:(j + 1) * INNER] += d
            d = delta("attn.to_out.0")
            if d is not None:
                block.attn.out_proj.weight += d
            d = delta("ff.net.0.proj")
            if d is not None:  # diffusers [value; gate] rows -> ComfyUI [gate; value]
                block.mlp.fc1.weight += torch.cat([d[FFN:], d[:FFN]], 0)
            d = delta("ff.net.2")
            if d is not None:
                block.mlp.fc2.weight += d
    return m


def close(a, b, tol=2e-4):
    err = float((a - b).abs().max())
    return err <= tol * max(1.0, float(b.abs().max())), f"max |diff| {err:.2e}, scale {float(b.abs().max()):.2f}"


def main():
    torch.manual_seed(0)
    net = tiny_net()
    base = run(net)
    sd = lora_state()
    layout = mm.PackedLayout(5, 2, 4, 4, 3, refs=inputs()[3]["refs"])
    kinds = [k for _, _, k in layout.segments]
    spans = refrow.ref_spans(layout)
    check("layout has picture + audio + video references", kinds.count("ref_img") == 2 and "ref_audio" in kinds, str(kinds))
    check("ref spans = the two ref_img segments, audio rows excluded",
          spans == tuple((a, b) for a, b, k in layout.segments if k == "ref_img"), str(spans))

    pic = tuple((a, b) for a, b, k in layout.segments if k == "ref_img")[:1]
    check("apply_to videos only = the video span, pictures only = the picture span",
          refrow.ref_spans(layout, refrow.APPLY_TO[1]) == spans[1:] and refrow.ref_spans(layout, refrow.APPLY_TO[2]) == pic,
          f"{refrow.ref_spans(layout, refrow.APPLY_TO[1])} / {refrow.ref_spans(layout, refrow.APPLY_TO[2])}")

    # --- 1. installed and removed through a real ModelPatcher --------------------------------------------------
    lora, alpha = build(sd)
    mp = patcher_for(net)
    lp = patcher_for(lora)
    patched = refrow.apply(mp, lora, lp, alpha, 1.0, "test")
    check("strength 0 returns the input model object", refrow.apply(mp, lora, lp, alpha, 0.0) is mp)
    check("the input patcher is left without patches", not mp.object_patches and refrow.MARKER not in mp.model_options)
    check("the LoRA rides in the additional models", patched.get_additional_models() == [lp])
    try:
        refrow.apply(patched, lora, lp, alpha, 1.0)
        check("a second node on the same path is refused", False)
    except ValueError:
        check("a second node on the same path is refused", True)
    patched.patch_model(load_weights=False)
    with_lora = run(net)
    patched.unpatch_model(unpatch_weights=False)
    check("the LoRA changes the output", float((with_lora - base).abs().max()) > 1e-3,
          f"max |diff| {float((with_lora - base).abs().max()):.3f}")
    check("unpatching restores the stock model bit for bit", torch.equal(run(net), base))
    check("forward attributes are the stock ones again",
          all(getattr(b.attn.qkv_proj.forward, "__self__", None) is b.attn.qkv_proj for b in net.blocks))

    # --- 2. zero LoRA = identity ------------------------------------------------------------------------------
    zero = {k: (torch.zeros_like(v) if "lora_B" in k else v) for k, v in sd.items()}
    zl, _ = build(zero)
    zp = refrow.apply(patcher_for(net), zl, patcher_for(zl), alpha, 1.0, "zero")
    zp.patch_model(load_weights=False)
    check("a LoRA with zero up weights is bit-identical to no LoRA", torch.equal(run(net), base))
    zp.unpatch_model(unpatch_weights=False)

    # --- 3. no reference rows: nothing happens ------------------------------------------------------------------
    def no_refs(p):
        return dict(p, refs=[], cond_video_latents=[], cond_audio_latents=[])
    base_plain = run(net, payload_edit=no_refs)
    patched.patch_model(load_weights=False)
    check("without picture / video references the model is untouched", torch.equal(run(net, payload_edit=no_refs), base_plain))
    patched.unpatch_model(unpatch_weights=False)

    # --- 4. the maths: every row a reference row == the LoRA merged into the weights ---------------------------
    for strength in (1.0, 0.6):
        want = run(merged_net(net, sd, strength, alpha))
        original_spans = refrow.ref_spans
        refrow.ref_spans = lambda layout, apply_to=None: ((0, int(layout.seq_len)),)
        try:
            p = refrow.apply(patcher_for(net), lora, lp, alpha, strength, "all rows")
            p.patch_model(load_weights=False)
            got = run(net)
            p.unpatch_model(unpatch_weights=False)
        finally:
            refrow.ref_spans = original_spans
        ok, detail = close(got, want)
        check(f"all rows adapted == merged weights (q, k, v, out, fc1 half swap, fc2), strength {strength}", ok, detail)
    check("and that differs from the reference-rows-only result",
          float((got - with_lora).abs().max()) > 1e-3)

    # --- 5. only the reference rows get the update (layer level) ------------------------------------------------
    merged0 = merged_net(net, sd, 1.0, alpha).blocks[0]  # made before patching: a deepcopy would carry the wrappers
    p = refrow.apply(patcher_for(net), lora, lp, alpha, 1.0, "rows")
    p.patch_model(load_weights=False)
    state_token = refrow._ACTIVE.set((p.object_patches["diffusion_model._run_blocks"].__closure__ and
                                      next(c.cell_contents for c in p.object_patches["diffusion_model._run_blocks"].__closure__
                                           if isinstance(c.cell_contents, refrow.State)), spans, layout.seq_len))
    try:
        x = torch.randn(layout.seq_len, HIDDEN)
        block = net.blocks[0]
        stock = torch.nn.functional.linear(x, block.attn.qkv_proj.weight)
        got = block.attn.qkv_proj(x)
        ref = torch.zeros(layout.seq_len, dtype=torch.bool)
        for a, b in spans:
            ref[a:b] = True
        check("qkv: rows outside the references are the stock output", torch.equal(got[~ref], stock[~ref]))
        full = torch.nn.functional.linear(x, merged0.attn.qkv_proj.weight)
        ok, detail = close(got[ref], full[ref], 1e-5)
        check("qkv: reference rows are the merged-weight output", ok, detail)
        stock_mlp = comfy.ops.linear_input_act(block.mlp.fc2, block.mlp.fc1(x), "swiglu")
        got_mlp = block.mlp(x)
        check("mlp: rows outside the references are the stock output", torch.equal(got_mlp[~ref], stock_mlp[~ref]))
        ok, detail = close(got_mlp[ref], merged0.mlp(x)[ref], 1e-5)
        check("mlp: the update is not zero", float((got_mlp[ref] - stock_mlp[ref]).abs().max()) > 1e-3)
        o = torch.randn(layout.seq_len, INNER)
        got_out = block.attn.out_proj(o)
        stock_out = torch.nn.functional.linear(o, block.attn.out_proj.weight)
        check("out_proj: rows outside the references are the stock output", torch.equal(got_out[~ref], stock_out[~ref]))
        ok2, detail2 = close(got_out[ref], merged0.attn.out_proj(o)[ref], 1e-5)
        check("out_proj: reference rows are the merged-weight output", ok2, detail2)
        check("mlp: reference rows are the merged-weight output", ok, detail)
    finally:
        refrow._ACTIVE.reset(state_token)
        p.unpatch_model(unpatch_weights=False)

    # --- 6. a pruned layout (token drop): spans follow the rows the blocks really get ---------------------------
    keep = torch.ones(layout.seq_len, dtype=torch.bool)
    a, b = spans[-1]
    keep[a + 1:b:2] = False  # drop every other row of the reference video
    pruned = copy.copy(layout)
    pruned.position_ids = layout.position_ids[keep]
    pruned.seq_len = int(keep.sum())
    segs, off = [], 0
    for sa, sb, kind in layout.segments:
        n = int(keep[sa:sb].sum())
        segs.append((off, off + n, kind))
        off += n
    pruned.segments = segs
    ps = refrow.ref_spans(pruned)
    check("pruned layout: the dropped video is still told from the picture",
          refrow.ref_spans(pruned, refrow.APPLY_TO[1]) == ps[1:] and refrow.ref_spans(pruned, refrow.APPLY_TO[2]) == ps[:1])
    pv = refrow.apply(patcher_for(net), lora, lp, alpha, 1.0, "video only", refrow.APPLY_TO[1])
    pv.patch_model(load_weights=False)
    video_only = run(net)
    pv.unpatch_model(unpatch_weights=False)
    pp = refrow.apply(patcher_for(net), lora, lp, alpha, 1.0, "pictures only", refrow.APPLY_TO[2])
    pp.patch_model(load_weights=False)
    pictures_only = run(net)
    pp.unpatch_model(unpatch_weights=False)
    check("videos only, pictures only and all references give three different results, none = no LoRA",
          min(float((x - y).abs().max()) for x, y in ((video_only, with_lora), (pictures_only, with_lora),
                                                      (video_only, pictures_only), (video_only, base), (pictures_only, base))) > 1e-4)
    check("pruned layout: reference spans shrink with the dropped rows",
          sum(y - x for x, y in ps) == sum(y - x for x, y in spans) - int((~keep).sum()), f"{spans} -> {ps}")

    # --- 7. a block replacement that skips the layers is reported, not silently ignored --------------------------
    def skip_block(args, extra):
        return {"img": args["img"]}
    p = refrow.apply(patcher_for(net), lora, lp, alpha, 1.0, "blocked")
    p.patch_model(load_weights=False)
    try:
        run(net, options={"patches_replace": {"dit": {("double_block", 1): skip_block}}})
        check("a block replacement that bypasses the layers raises", False)
    except RuntimeError as e:
        check("a block replacement that bypasses the layers raises", "reached" in str(e), str(e)[:60])
    p.unpatch_model(unpatch_weights=False)

    # --- 7b. the MLP given the sequence in pieces (ComfyUI #18298 halves it above 8192 rows) ---------------------
    def pieces_forward(split):
        """DiTBlock.forward of ComfyUI >= #18298 with the MLP run over `split(h)` instead of two halves."""
        def forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options={}, attention=None):
            attention = self.attn if attention is None else attention
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(t_emb)
            h = mm._mod_scale_shift(self.norm1(x), shift_msa, scale_msa, mod_segments)
            x = mm._mod_gate(x, gate_msa, attention(h, rope_freqs=rope_freqs, transformer_options=transformer_options),
                             mod_segments)
            h = mm._mod_scale_shift(self.norm2(x), shift_mlp, scale_mlp, mod_segments)
            for hs in split(h):
                hs.copy_(self.mlp(hs))
            return mm._mod_gate(x, gate_mlp, h, mod_segments)
        return forward

    def run_in_pieces(patcher, split):
        stock_forward = mm.DiTBlock.forward
        mm.DiTBlock.forward = pieces_forward(split)
        try:
            if patcher is None:
                return run(net)
            patcher.patch_model(load_weights=False)
            try:
                return run(net)
            finally:
                patcher.unpatch_model(unpatch_weights=False)
        finally:
            mm.DiTBlock.forward = stock_forward

    seq = int(layout.seq_len)
    ok, detail = close(run_in_pieces(None, lambda h: h.tensor_split(2)), base, 1e-5)
    check("pieces: the stand-in block forward equals the stock one without the LoRA", ok, detail)
    cut, later = set(), set()
    for n in (2, 3, 5):
        edges = [int(piece[0]) for piece in torch.arange(seq).tensor_split(n)[1:]]  # first row of each later piece
        for a, b in spans:
            cut.update(n for e in edges if a < e < b)
            later.update(n for e in edges if a >= e)
        p = refrow.apply(patcher_for(net), lora, lp, alpha, 1.0, f"{n} pieces")
        ok, detail = close(run_in_pieces(p, lambda h, n=n: h.tensor_split(n)), with_lora, 1e-5)
        check(f"pieces: MLP in {n} pieces gives the one-call result", ok, f"{detail}; rows {seq}, pieces start at {edges}, refs {spans}")
    check("pieces: the splits tried cut a reference span and put one in a later piece", cut and later,
          f"cut by {sorted(cut)}, later piece in {sorted(later)}")
    p = refrow.apply(patcher_for(net), lora, lp, alpha, 1.0, "video only, pieces", refrow.APPLY_TO[1])
    ok, detail = close(run_in_pieces(p, lambda h: h.tensor_split(2)), video_only, 1e-5)
    check("pieces: reference videos only gives its one-call result", ok, detail)
    original_spans = refrow.ref_spans
    refrow.ref_spans = lambda layout, apply_to=None: ((0, int(layout.seq_len)),)
    try:
        p = refrow.apply(patcher_for(net), lora, lp, alpha, 1.0, "all rows, pieces")
        ok, detail = close(run_in_pieces(p, lambda h: h.tensor_split(3)), run(merged_net(net, sd, 1.0, alpha)))
    finally:
        refrow.ref_spans = original_spans
    check("pieces: all rows adapted == merged weights", ok, detail)
    p = refrow.apply(patcher_for(net), lora, lp, alpha, 1.0, "overlapping pieces")
    try:
        run_in_pieces(p, lambda h: (h[:2 * seq // 3], h[seq // 3:]))
        check("pieces that do not add up to the sequence raise", False)
    except RuntimeError as e:
        check("pieces that do not add up to the sequence raise", "does not know" in str(e), str(e)[:70])
    p = refrow.apply(patcher_for(net), lora, lp, alpha, 1.0, "after a failed run")
    p.patch_model(load_weights=False)
    ok, detail = close(run(net), with_lora, 1e-6)
    p.unpatch_model(unpatch_weights=False)
    check("a run after the failed one starts clean", ok, detail)
    if hasattr(mm, "MLP_CHUNK_TOKENS"):  # this ComfyUI splits by itself: make the tiny sequence long enough for it
        stock_limit = mm.MLP_CHUNK_TOKENS
        mm.MLP_CHUNK_TOKENS = 8
        try:
            p = refrow.apply(patcher_for(net), lora, lp, alpha, 1.0, "core halves")
            p.patch_model(load_weights=False)
            got = run(net)
            p.unpatch_model(unpatch_weights=False)
        finally:
            mm.MLP_CHUNK_TOKENS = stock_limit
        ok, detail = close(got, with_lora, 1e-5)
        check("this ComfyUI's own MLP halves give the one-call result", ok, detail)
    else:
        print("SKIP core MLP halves (this ComfyUI calls the MLP once; needs #18298)")

    # --- 8. wrong file ---------------------------------------------------------------------------------------
    try:
        refrow.RefRowLoRA.from_state_dict({"lora_unet_x.lora_down.weight": torch.zeros(1, 1)}, BLOCKS)
        check("an ordinary LoRA file is refused", False)
    except ValueError:
        check("an ordinary LoRA file is refused", True)

    # --- 9. the authors' block replacement gives the same output -------------------------------------------------
    official = os.environ.get("CODECOPSD_OFFICIAL")
    if official and (Path(official) / "patch.py").is_file():
        pkg = types.ModuleType("codecopsd_official")
        pkg.__path__ = [official]
        sys.modules["codecopsd_official"] = pkg
        op = importlib.import_module("codecopsd_official.patch")
        ol, opatch = op.RefRowLoRA.load({k: v.clone() for k, v in sd.items()}, alpha, BLOCKS)
        ours_l, _ = refrow.RefRowLoRA.from_state_dict(sd, BLOCKS)
        ours_l.load_state_dict(_)  # bf16 factors, as theirs
        ours_l.requires_grad_(False)
        options = {"patches_replace": {"dit": {("double_block", i): op.BlockPatch(ol, opatch, i) for i in range(BLOCKS)}},
                   "codecopsd_blocks": net.blocks}
        theirs = run(net, options=options)
        p = refrow.apply(patcher_for(net), ours_l, patcher_for(ours_l), alpha, 1.0, "vs official")
        p.patch_model(load_weights=False)
        ours = run(net)
        p.unpatch_model(unpatch_weights=False)
        ok, detail = close(ours, theirs, 1e-5)
        check("same output as the official CodecOPSD block replacement (bf16 factors)", ok, detail)
        check("  (and both differ from no LoRA)", float((theirs - base).abs().max()) > 1e-3)
    else:
        print("SKIP official comparison (set CODECOPSD_OFFICIAL to a CodecOPSD/comfyui checkout)")

    failed = [n for n, ok in CHECKS if not ok]
    print(f"\n{len(CHECKS) - len(failed)}/{len(CHECKS)} checks passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
