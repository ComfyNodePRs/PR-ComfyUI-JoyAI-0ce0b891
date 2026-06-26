"""ComfyUI-JoyAI — JoyAI-Image-Edit for ComfyUI.

Ships the JoyAI-Image-Edit integration as a self-contained custom node. It
installs *additive*, idempotent hooks into ComfyUI's model detection and
text-encoder loading, vendors the JoyImage MMDiT and its Qwen3-VL-8B text
encoder, and registers a ``JoyImage`` supported-models entry, so a (ComfyUI
native) JoyAI-Image-Edit checkpoint loads through the stock *Load Diffusion
Model* / *Load CLIP* / *Load VAE* / *KSampler* path with **no edits to core
ComfyUI**.
"""

from __future__ import annotations

import logging

_LOGGER = logging.getLogger("JoyAI")


def log(msg: str) -> None:
    _LOGGER.info("[JoyAI] %s", msg)
