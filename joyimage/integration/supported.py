"""``supported_models`` entry that UNETLoader matches against for JoyAI-Image-Edit.

Vendored from the ComfyUI native integration PR (Comfy-Org/ComfyUI#14428,
``comfy.supported_models.JoyImage``). The only edits are import-path adjustments
so ``get_model`` / ``clip_target`` point at this node's vendored ``model_base``
and ``text_encoder`` instead of ``comfy.model_base`` / ``comfy.text_encoders``.

It matches on ``image_model == "joyimage"`` (produced by ``detection``), reuses
the stock Wan 2.1 latent format and VAE, and reuses the Qwen3-VL-8B text encoder.
"""

from __future__ import annotations

import torch

import comfy.latent_formats as latent_formats
import comfy.supported_models_base as supported_models_base

from . import model_base


class JoyImage(supported_models_base.BASE):
    unet_config = {
        "image_model": "joyimage",
    }

    # multiplier=1000: the transformer's time embedding is trained on t in [0,1000].
    # ModelSamplingDiscreteFlow.timestep(sigma)=sigma*multiplier yields that range; the
    # multiplier cancels in the sigma table, so it only rescales the timestep value.
    sampling_settings = {
        "multiplier": 1000,
        "shift": 1.5,
    }

    memory_usage_factor = 1.8

    unet_extra_config = {
        "theta": 10000,
        "rope_dim_list": [16, 56, 56],
    }

    latent_format = latent_formats.Wan21  # AutoencoderKLWan: z_dim=16, scale_factor_spatial=8, scale_factor_temporal=4.

    supported_inference_dtypes = [torch.bfloat16, torch.float32]

    vae_key_prefix = ["vae."]
    text_encoder_key_prefix = ["text_encoders."]

    def get_model(self, state_dict, prefix="", device=None):
        out = model_base.JoyImage(self, device=device)
        return out

    def clip_target(self, state_dict={}):
        # Imported lazily so this module stays importable without the text-encoder deps loaded;
        # the import is only resolved when a checkpoint is actually loaded.
        import comfy.text_encoders.hunyuan_video

        from . import text_encoder as joyimage_te

        pref = self.text_encoder_key_prefix[0]
        qwen3vl_detect = comfy.text_encoders.hunyuan_video.llama_detect(state_dict, "{}qwen3vl.transformer.".format(pref))
        return supported_models_base.ClipTarget(joyimage_te.JoyImageTokenizer, joyimage_te.te(**qwen3vl_detect))


class JoyImagePlus(JoyImage):
    """JoyAI-Image-Edit-Plus supported-model entry.

    The text encoder, Wan 2.1 latent format and flow schedule are shared with
    the original model. Only the MMDiT input layout and sampler wrapper differ.
    """

    unet_config = {
        "image_model": "joyimage_plus",
    }

    def get_model(self, state_dict, prefix="", device=None):
        return model_base.JoyImagePlus(self, device=device)
