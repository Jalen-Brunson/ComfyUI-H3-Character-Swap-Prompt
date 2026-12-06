"""H3 Character Swap Prompt: the prompt nodes for a MiniMax H3 character-swap LoRA, and the CodecOPSD ref-row
LoRA node the example workflow uses with TARA-H3's token drop."""
import logging
import sys

from .nodes import NODE_CLASS_MAPPINGS as _PROMPT_NODES, NODE_DISPLAY_NAME_MAPPINGS as _PROMPT_NAMES

NODE_CLASS_MAPPINGS = dict(_PROMPT_NODES)
NODE_DISPLAY_NAME_MAPPINGS = dict(_PROMPT_NAMES)

# The prompt nodes are plain Python and also load outside ComfyUI (tests, scripts). The CodecOPSD node needs
# ComfyUI's model code, so it is added only inside a running ComfyUI, and a failure there never takes the
# prompt nodes down with it.
if "comfy.model_management" in sys.modules:
    try:
        from . import codecopsd_node as _codecopsd
        NODE_CLASS_MAPPINGS.update(_codecopsd.NODE_CLASS_MAPPINGS)
        NODE_DISPLAY_NAME_MAPPINGS.update(_codecopsd.NODE_DISPLAY_NAME_MAPPINGS)
    except Exception:
        logging.exception("[H3 Character Swap Prompt] the CodecOPSD Ref-Row LoRA node could not be loaded "
                          "(it needs a ComfyUI with native MiniMax H3); the prompt nodes still work")

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
