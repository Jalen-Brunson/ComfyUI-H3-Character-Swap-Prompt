"""CodecOPSD reference-row LoRA node for native MiniMax H3 (works beside TARA-H3). The math is in codecopsd_refrow.py."""
import folder_paths

from . import codecopsd_refrow as refrow


class H3CodecOPSDRefRowLoRA:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "lora_name": (folder_paths.get_filename_list("loras"), {
                "tooltip": "The CodecOPSD H3 Ref2VA LoRA (codecopsd_minimax_h3_ref2va.safetensors). Not a normal "
                           "LoRA: do not load it with a LoRA loader."}),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                                   "tooltip": "1 = as trained. 0 = off (the model passes through unchanged)."}),
        }, "optional": {
            "apply_to": (refrow.APPLY_TO, {
                "default": refrow.APPLY_TO[0],
                "tooltip": "all references = as the LoRA was trained (pictures and reference videos).\n"
                           "reference videos only = the pictures are read by the stock model (use it when the LoRA "
                           "pulls clothing or background out of the reference pictures).\n"
                           "reference pictures only = for comparison."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "model/patch/minimax"
    DESCRIPTION = ("CodecOPSD LoRA on the reference rows only (pictures and reference videos), for a model whose "
                   "reference tokens are pruned. It does not prune by itself: use it with TARA-H3's "
                   "reference_token_drop (or TARA-H3 Reference Token Drop). Works with TARA, PDD and other LoRAs; "
                   "place it anywhere before the sampler.")

    def apply(self, model, lora_name, strength=1.0, apply_to=refrow.APPLY_TO[0]):
        if strength == 0:
            return (model,)
        path = folder_paths.get_full_path_or_raise("loras", lora_name)
        net = model.get_model_object("diffusion_model")
        if type(net).__name__ != "MiniMaxH3Model":
            raise ValueError("The CodecOPSD ref-row LoRA needs a native ComfyUI MiniMax H3 (Ref2VA) model.")
        lora, patcher, alpha, _ = refrow.load_lora(path, len(net.blocks))
        return (refrow.apply(model, lora, patcher, alpha, strength, name=lora_name.rsplit("/", 1)[-1], apply_to=apply_to),)


NODE_CLASS_MAPPINGS = {"H3CodecOPSDRefRowLoRA": H3CodecOPSDRefRowLoRA}
NODE_DISPLAY_NAME_MAPPINGS = {"H3CodecOPSDRefRowLoRA": "CodecOPSD Ref-Row LoRA (H3, works with TARA)"}
