"""Unambiguous model-loader node for JoyAI-Image-Edit-Plus."""

from __future__ import annotations

import torch

import folder_paths
from comfy_api.latest import io

from ..integration.loader import load_joyimage_edit_plus_diffusers_model, load_joyimage_edit_plus_model


class LoadJoyImageEditPlusModel(io.ComfyNode):
    """Load Plus explicitly when checkpoint metadata does not identify it."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LoadJoyImageEditPlusModel",
            display_name="Load JoyImage Edit Plus Model",
            category="model/loaders",
            inputs=[
                io.Combo.Input(
                    "model_name",
                    options=folder_paths.get_filename_list("diffusion_models"),
                    tooltip="The JoyAI-Image-Edit-Plus transformer in models/diffusion_models.",
                ),
                io.Combo.Input(
                    "weight_dtype",
                    options=["default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2"],
                    default="default",
                    advanced=True,
                ),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model_name, weight_dtype="default") -> io.NodeOutput:
        model_options = {}
        if weight_dtype == "fp8_e4m3fn":
            model_options["dtype"] = torch.float8_e4m3fn
        elif weight_dtype == "fp8_e4m3fn_fast":
            model_options["dtype"] = torch.float8_e4m3fn
            model_options["fp8_optimizations"] = True
        elif weight_dtype == "fp8_e5m2":
            model_options["dtype"] = torch.float8_e5m2

        model_path = folder_paths.get_full_path_or_raise("diffusion_models", model_name)
        return io.NodeOutput(load_joyimage_edit_plus_model(model_path, model_options=model_options))


class LoadJoyImageEditPlusDiffusersModel(io.ComfyNode):
    """Load the official Plus Diffusers transformer shards without packing."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LoadJoyImageEditPlusDiffusersModel",
            display_name="Load JoyImage Edit Plus Diffusers Model",
            category="model/loaders",
            inputs=[
                io.String.Input(
                    "path",
                    default="",
                    multiline=False,
                    tooltip=(
                        "Path to JoyAI-Image-Edit-Plus-Diffusers, its transformer/ folder, "
                        "or transformer/diffusion_pytorch_model.safetensors.index.json."
                    ),
                ),
                io.Combo.Input(
                    "weight_dtype",
                    options=["default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2"],
                    default="default",
                    advanced=True,
                ),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, path, weight_dtype="default") -> io.NodeOutput:
        model_options = {}
        if weight_dtype == "fp8_e4m3fn":
            model_options["dtype"] = torch.float8_e4m3fn
        elif weight_dtype == "fp8_e4m3fn_fast":
            model_options["dtype"] = torch.float8_e4m3fn
            model_options["fp8_optimizations"] = True
        elif weight_dtype == "fp8_e5m2":
            model_options["dtype"] = torch.float8_e5m2

        path = str(path).strip()
        if not path:
            raise ValueError(
                "Load JoyImage Edit Plus Diffusers Model requires a path to the "
                "Diffusers repository, transformer/ directory, or safetensors index JSON."
            )
        return io.NodeOutput(load_joyimage_edit_plus_diffusers_model(path, model_options=model_options))
