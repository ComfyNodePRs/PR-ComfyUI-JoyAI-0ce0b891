"""Idempotent registration of the JoyAI-Image-Edit integration.

Called once at extension load. Installs:
  * the ``detect_unet_config`` patch so stock ``UNETLoader`` routes a
    JoyAI-Image-Edit transformer to ``JoyImage``;
  * the ``load_text_encoder_state_dicts`` patch + CLIPLoader dropdown entry so
    stock ``CLIPLoader`` routes the Qwen3-VL-8B encoder to the JoyImage encoder;
  * the ``JoyImage`` entry into ``comfy.supported_models.models``.
"""

from __future__ import annotations

import comfy.supported_models

from .. import log
from . import clip, detection
from .supported import JoyImage, JoyImagePlus


def register() -> None:
    """Idempotent. Safe to call on every extension load / dev reload."""
    detection.install()
    clip.install()

    models = comfy.supported_models.models
    added = []
    # image_model is unique for each variant, but both should precede generic
    # model entries. Insert in reverse so Plus remains before the base class.
    for supported_model in (JoyImage, JoyImagePlus):
        if supported_model not in models:
            models.insert(0, supported_model)
            added.append(supported_model.__name__)
    if added:
        log(f"registered {', '.join(added)} in supported_models (total: {len(models)} entries)")
    else:
        log("JoyImage and JoyImagePlus already registered in supported_models")
