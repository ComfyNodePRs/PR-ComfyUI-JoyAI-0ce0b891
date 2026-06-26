"""Explicit loaders for JoyAI-Image-Edit-Plus checkpoints."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import comfy.sd
import comfy.utils
from safetensors import safe_open


_DIFFUSERS_TRANSFORMER_INDEX = "diffusion_pytorch_model.safetensors.index.json"


def _select_plus_model_from_state_dict(
    state_dict,
    metadata=None,
    unet_path=None,
    model_options=None,
    disable_dynamic=False,
):
    if model_options is None:
        model_options = {}

    # JD's original training checkpoint stores transformer weights under a
    # top-level ``model`` mapping; Comfy's diffusion loader expects the tensor
    # mapping itself. Diffusers exports are already flat and pass through.
    if isinstance(state_dict.get("model"), dict):
        state_dict = state_dict["model"]

    metadata = dict(metadata or {})
    metadata["joyimage_variant"] = "plus"
    model = comfy.sd.load_diffusion_model_state_dict(
        state_dict,
        model_options=model_options,
        metadata=metadata,
        disable_dynamic=disable_dynamic,
    )
    if model is None:
        suffix = f": {unet_path}" if unet_path is not None else ""
        raise RuntimeError(f"Could not load JoyAI-Image-Edit-Plus checkpoint{suffix}")
    return model


def load_joyimage_edit_plus_model(unet_path, model_options=None, disable_dynamic=False):
    """Load a Plus checkpoint without relying on filename or tensor-shape guesses.

    Plus and the original JoyAI edit checkpoint deliberately share their state
    dict structure. This loader supplies a small in-memory metadata marker to
    the normal Comfy loader, selecting the correct sampling wrapper without
    modifying the checkpoint on disk.
    """
    if model_options is None:
        model_options = {}
    state_dict, metadata = comfy.utils.load_torch_file(unet_path, return_metadata=True)
    model = _select_plus_model_from_state_dict(
        state_dict,
        metadata=metadata,
        unet_path=unet_path,
        model_options=model_options,
        disable_dynamic=disable_dynamic,
    )
    model.cached_patcher_init = (
        load_joyimage_edit_plus_model,
        # Keep ``disable_dynamic`` out of cached args: ModelPatcher supplies it
        # as a keyword when it needs a non-dynamic delegate.
        (unet_path, model_options),
    )
    return model


def resolve_diffusers_transformer_index(path_or_dir: str | Path) -> Path:
    """Resolve a Diffusers JoyAI Plus transformer shard index.

    Accepts any of:

    * the ``transformer/`` directory;
    * the parent Diffusers repository directory;
    * the index JSON file itself.
    """
    path = Path(path_or_dir).expanduser()
    if path.is_file():
        if path.name != _DIFFUSERS_TRANSFORMER_INDEX:
            raise ValueError(
                "Expected a Diffusers transformer index named "
                f"{_DIFFUSERS_TRANSFORMER_INDEX!r}, got: {path}"
            )
        return path

    candidates = [
        path / _DIFFUSERS_TRANSFORMER_INDEX,
        path / "transformer" / _DIFFUSERS_TRANSFORMER_INDEX,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        "Could not find JoyAI-Image-Edit-Plus Diffusers transformer index. "
        "Point the node at the repository directory, its transformer/ directory, "
        f"or {_DIFFUSERS_TRANSFORMER_INDEX}."
    )


def _load_diffusers_transformer_state_dict(index_path: Path, device: str = "cpu"):
    with index_path.open("r", encoding="utf-8") as handle:
        index = json.load(handle)

    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"Invalid Diffusers safetensors index: {index_path}")

    shard_to_keys: dict[str, list[str]] = defaultdict(list)
    for key, shard_name in weight_map.items():
        shard_to_keys[shard_name].append(key)

    state_dict = {}
    metadata = {}
    for shard_name in sorted(shard_to_keys):
        shard_path = index_path.parent / shard_name
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing JoyAI Plus transformer shard: {shard_path}")
        with safe_open(str(shard_path), framework="pt", device=device) as shard:
            shard_metadata = shard.metadata() or {}
            metadata.update(shard_metadata)
            for key in shard_to_keys[shard_name]:
                state_dict[key] = shard.get_tensor(key)

    metadata["joyimage_variant"] = "plus"
    return state_dict, metadata


def load_joyimage_edit_plus_diffusers_model(path_or_dir, model_options=None, disable_dynamic=False):
    """Load the Plus transformer directly from Diffusers sharded safetensors.

    This bypasses the optional packing step. It still reads the same ~30 GB of
    transformer weights at model-load time, but it does not require creating a
    second merged checkpoint file.
    """
    if model_options is None:
        model_options = {}

    index_path = resolve_diffusers_transformer_index(path_or_dir)
    state_dict, metadata = _load_diffusers_transformer_state_dict(index_path)
    model = _select_plus_model_from_state_dict(
        state_dict,
        metadata=metadata,
        unet_path=str(index_path),
        model_options=model_options,
        disable_dynamic=disable_dynamic,
    )
    model.cached_patcher_init = (
        load_joyimage_edit_plus_diffusers_model,
        (str(index_path), model_options),
    )
    return model
