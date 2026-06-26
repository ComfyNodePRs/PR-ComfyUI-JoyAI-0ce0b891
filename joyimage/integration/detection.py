"""Monkey-patch ``comfy.model_detection.detect_unet_config`` to recognize
JoyAI-Image-Edit.

JoyImage is its own DiT (not a Flux/Qwen subclass), and its marker keys
(``double_blocks.0.attn.img_attn_qkv.weight`` + ``condition_embedder.time_embedder.*``
+ a 5D ``img_in`` Conv3d) are unique in the stock detector, so we test for them
*first* and short-circuit to the ``joyimage`` config. Anything that isn't
JoyImage is handed straight to the original detector unchanged.

This is the same ``image_model="joyimage"`` config the native PR
(Comfy-Org/ComfyUI#14428) builds inside ``detect_unet_config``; the only
difference is that here it lives in a wrapper instead of an inline branch.
"""

from __future__ import annotations

import comfy.model_detection

from .. import log

_ORIGINAL_DETECT = comfy.model_detection.detect_unet_config

_ATTENTION_QKV = (
    "double_blocks.0.attn.img_attn_qkv.weight",  # Diffusers / custom-node layout
    "double_blocks.0.img_attn_qkv.weight",       # official original checkpoint layout
)


def _metadata_says_plus(metadata) -> bool:
    """Return true only for an explicit JoyAI Image Edit Plus metadata tag.

    Base and Plus use the same tensor shapes and state-dict names, so no key
    inspection can distinguish them. Safetensors metadata is the only safe
    automatic signal; untagged Plus files must use Load JoyImage Edit Plus
    Model, which supplies this explicit selection.
    """
    if not metadata:
        return False
    values = " ".join(f"{key} {value}" for key, value in metadata.items()).lower()
    return (
        "joyimage_variant plus" in values
        or "joyimage edit plus" in values
        or "joyai image edit plus" in values
        or ("joy" in values and "image" in values and "edit" in values and "plus" in values)
    )


def _is_joyimage(state_dict, key_prefix):
    k_qkv = next(
        ("{}{}".format(key_prefix, suffix) for suffix in _ATTENTION_QKV
         if "{}{}".format(key_prefix, suffix) in state_dict),
        None,
    )
    k_time = "{}condition_embedder.time_embedder.linear_1.weight".format(key_prefix)
    k_img = "{}img_in.weight".format(key_prefix)
    return (
        k_qkv is not None
        and k_time in state_dict
        and k_img in state_dict
        and len(state_dict[k_img].shape) == 5
    )


def _joyimage_config(state_dict, key_prefix, image_model="joyimage"):
    img_in = state_dict["{}img_in.weight".format(key_prefix)]
    dit_config = {}
    dit_config["image_model"] = image_model
    dit_config["in_channels"] = img_in.shape[1]
    dit_config["hidden_size"] = img_in.shape[0]
    dit_config["patch_size"] = list(img_in.shape[2:])
    dit_config["num_layers"] = comfy.model_detection.count_blocks(
        state_dict.keys(), "{}double_blocks.".format(key_prefix) + "{}."
    )
    q_norm_key = next(
        "{}{}".format(key_prefix, suffix)
        for suffix in (
            "double_blocks.0.attn.img_attn_q_norm.weight",
            "double_blocks.0.img_attn_q_norm.weight",
        )
        if "{}{}".format(key_prefix, suffix) in state_dict
    )
    head_dim = state_dict[q_norm_key].shape[0]
    dit_config["num_attention_heads"] = dit_config["hidden_size"] // head_dim
    # text_dim from the text-embedder input projection
    dit_config["text_dim"] = state_dict["{}condition_embedder.text_embedder.linear_1.weight".format(key_prefix)].shape[1]
    return dit_config


def _patched_detect_unet_config(state_dict, key_prefix, metadata=None):
    if _is_joyimage(state_dict, key_prefix):
        image_model = "joyimage_plus" if _metadata_says_plus(metadata) else "joyimage"
        log(f"model detection: matched JoyAI-Image-Edit ({image_model})")
        return _joyimage_config(state_dict, key_prefix, image_model=image_model)
    return _ORIGINAL_DETECT(state_dict, key_prefix, metadata=metadata)


def install() -> None:
    if getattr(comfy.model_detection.detect_unet_config, "_joyimage_patched", False):
        return
    _patched_detect_unet_config._joyimage_patched = True  # type: ignore[attr-defined]
    comfy.model_detection.detect_unet_config = _patched_detect_unet_config
    log("model detection hook installed (UNETLoader will auto-route JoyAI-Image-Edit checkpoints)")
