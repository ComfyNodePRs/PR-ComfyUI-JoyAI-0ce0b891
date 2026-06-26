"""Route a JoyAI-Image-Edit Qwen3-VL-8B encoder through the stock *Load CLIP*.

The native PR (Comfy-Org/ComfyUI#14428) adds a ``"joyimage"`` entry to the
``CLIPLoader`` dropdown, a ``CLIPType.JOYIMAGE`` enum value, and a
``detect_te_model`` branch. We reproduce that **without editing core ComfyUI**:

  * We append ``"joyimage"`` to the ``CLIPLoader`` type dropdown (cosmetic /
    discoverability). Selecting it resolves — via the stock
    ``getattr(CLIPType, type.upper(), STABLE_DIFFUSION)`` fallback, since there
    is no real ``CLIPType.JOYIMAGE`` member — to ``CLIPType.STABLE_DIFFUSION``.
  * We wrap ``comfy.sd.load_text_encoder_state_dicts``: when a state dict has
    the raw-HF Qwen3-VL (`model.language_model.*` + `model.visual.*`) layout
    **and** ``clip_type`` is the default ``STABLE_DIFFUSION``, we build the
    JoyImage text encoder. Any other ``clip_type`` (FLUX / FLUX2 / IDEOGRAM4 /
    BOOGU / KREA2 …) is left to the original loader, so other models that reuse
    Qwen3-VL are never hijacked.

The all-in-one-checkpoint path does not go through here at all — that is handled
by ``supported.JoyImage.clip_target``.
"""

from __future__ import annotations

import comfy.sd
import comfy.supported_models_base
import comfy.text_encoders.long_clipl
import comfy.utils

from .. import log
from . import text_encoder as joyimage_te

_JOYIMAGE_TYPE = "joyimage"

# Raw-HF ``Qwen3VLForConditionalGeneration`` markers (language tower q_norm + the
# vision tower patch embed); the native detect_te_model uses the same two keys.
_RAW_LM = "model.language_model.layers.0.self_attn.q_norm.weight"
_RAW_VIS = "model.visual.patch_embed.proj.weight"

# Remap the raw-HF layout into the Qwen3-VL namespace the encoder loads from.
_REMAP = {
    "model.language_model.": "model.",
    "model.visual.": "visual.",
    "lm_head.": "model.lm_head.",
}


def _is_joyimage_te(sd) -> bool:
    return _RAW_LM in sd and _RAW_VIS in sd


# ---------------------------------------------------------------------------
# load_text_encoder_state_dicts hook
# ---------------------------------------------------------------------------

_ORIGINAL_LOAD_TE = comfy.sd.load_text_encoder_state_dicts


def _patched_load_text_encoder_state_dicts(state_dicts=[], embedding_directory=None, clip_type=None, model_options=None, disable_dynamic=False):
    clip_type = clip_type if clip_type is not None else comfy.sd.CLIPType.STABLE_DIFFUSION
    model_options = model_options if model_options is not None else {}

    # Only intervene for a raw-HF Qwen3-VL-8B encoder loaded with the *default*
    # clip_type (== what the "joyimage" dropdown entry resolves to). This avoids
    # hijacking Qwen3-VL encoders that other models load with their own type.
    handled = None
    if clip_type == comfy.sd.CLIPType.STABLE_DIFFUSION:
        for sd in state_dicts:
            if _is_joyimage_te(sd):
                handled = sd
                break

    if handled is None:
        return _ORIGINAL_LOAD_TE(
            state_dicts=state_dicts,
            embedding_directory=embedding_directory,
            clip_type=clip_type,
            model_options=model_options,
            disable_dynamic=disable_dynamic,
        )

    # Remap the matched encoder(s) into the Qwen3-VL namespace, then build the
    # JoyImage text encoder around them.
    clip_data = [comfy.utils.state_dict_prefix_replace(sd, _REMAP) if _is_joyimage_te(sd) else sd for sd in state_dicts]
    clip_target = comfy.supported_models_base.ClipTarget(
        joyimage_te.JoyImageTokenizer,
        joyimage_te.te(**comfy.sd.llama_detect(clip_data)),
    )

    tokenizer_data = {}
    parameters = 0
    for c in clip_data:
        parameters += comfy.utils.calculate_parameters(c)
        tokenizer_data, model_options = comfy.text_encoders.long_clipl.model_options_long_clip(c, tokenizer_data, model_options)

    log("CLIPLoader: routing Qwen3-VL-8B -> JoyAI-Image-Edit text encoder")
    return comfy.sd.CLIP(
        clip_target,
        embedding_directory=embedding_directory,
        parameters=parameters,
        tokenizer_data=tokenizer_data,
        state_dict=clip_data,
        model_options=model_options,
        disable_dynamic=disable_dynamic,
    )


# ---------------------------------------------------------------------------
# CLIPLoader dropdown entry (cosmetic / discoverability)
# ---------------------------------------------------------------------------

def _install_dropdown() -> None:
    """Append ``"joyimage"`` to the stock CLIPLoader type dropdown.

    Best-effort: if the node shape differs (e.g. a future ComfyUI redefines
    CLIPLoader), this is skipped — the encoder still routes correctly when the
    user picks the default type, because the load hook keys off the state dict.
    """
    try:
        import nodes

        loader = nodes.CLIPLoader
        if getattr(loader, "_joyimage_dropdown_patched", False):
            return
        original_input_types = loader.INPUT_TYPES

        def _patched_input_types(s):
            d = original_input_types()
            type_field = d["required"]["type"]
            options = list(type_field[0])
            if _JOYIMAGE_TYPE not in options:
                options.append(_JOYIMAGE_TYPE)
            d["required"]["type"] = (options,) + tuple(type_field[1:])
            return d

        loader.INPUT_TYPES = classmethod(_patched_input_types)
        loader._joyimage_dropdown_patched = True
        log('CLIPLoader dropdown: added "joyimage" type')
    except Exception as exc:  # pragma: no cover - defensive, never fatal
        log(f'CLIPLoader dropdown patch skipped ({exc}); pick any type for the JoyImage encoder')


def install() -> None:
    if not getattr(comfy.sd.load_text_encoder_state_dicts, "_joyimage_patched", False):
        _patched_load_text_encoder_state_dicts._joyimage_patched = True  # type: ignore[attr-defined]
        comfy.sd.load_text_encoder_state_dicts = _patched_load_text_encoder_state_dicts
        log("CLIPLoader hook installed (stock CLIPLoader will auto-route the JoyImage Qwen3-VL-8B encoder)")
    _install_dropdown()
