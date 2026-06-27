"""JoyAI-Image-Edit nodes.

Two model-specific nodes the generic Comfy nodes can't express:

  * ``TextEncodeJoyImageEdit`` / ``TextEncodeJoyImageEditPlus`` — bucket + encode
    the prompt with the reference image(s) through the Qwen3-VL-8B encoder and
    attach the reference latent(s) to the conditioning.

Everything else in a JoyImage workflow uses stock nodes (Load Diffusion Model /
CLIPLoader / VAELoader / KSampler / VAEDecode), enabled by the integration hooks
in ``joyimage.integration``. There is deliberately **no** custom model loader:
Base and Plus checkpoints are byte-identical in keys/shapes, so a Plus checkpoint
is routed by the stock Load Diffusion Model node off its ``joyimage_variant=plus``
safetensors metadata (written into the file when it is packed for ComfyUI).
"""

from __future__ import annotations

from .text_encode import TextEncodeJoyImageEdit, TextEncodeJoyImageEditPlus

NODE_CLASSES: tuple = (
    TextEncodeJoyImageEdit,
    TextEncodeJoyImageEditPlus,
)

__all__ = ["NODE_CLASSES"]
