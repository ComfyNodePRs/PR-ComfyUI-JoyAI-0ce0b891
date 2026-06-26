"""JoyAI-Image-Edit nodes.

One model-specific node the generic Comfy nodes can't express:

  * ``TextEncodeJoyImageEdit`` — buckets + encodes the prompt with the reference
    image through the Qwen3-VL-8B encoder and attaches the reference latent to
    the conditioning.

Everything else in a JoyImage workflow uses stock nodes (UNETLoader /
CLIPLoader / VAELoader / KSampler / VAEDecode), enabled by the integration hooks
in ``joyimage.integration``.
"""

from __future__ import annotations

from .text_encode import TextEncodeJoyImageEdit, TextEncodeJoyImageEditPlus
from .load_plus_model import LoadJoyImageEditPlusDiffusersModel, LoadJoyImageEditPlusModel

NODE_CLASSES: tuple = (
    LoadJoyImageEditPlusDiffusersModel,
    LoadJoyImageEditPlusModel,
    TextEncodeJoyImageEdit,
    TextEncodeJoyImageEditPlus,
)

__all__ = ["NODE_CLASSES"]
