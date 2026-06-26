"""``BaseModel`` wrapper that wires the JoyImage MMDiT into Comfy sampling.

Vendored from the ComfyUI native integration PR (Comfy-Org/ComfyUI#14428,
``comfy.model_base.JoyImage``). The only edits are import-path adjustments so it
points at this node's vendored transformer instead of ``comfy.ldm.joyimage`` and
pulls ``BaseModel`` / ``ModelType`` / ``convert_tensor`` from ``comfy.model_base``.

The 6D reference-latent stacking + ``[last, first, ...]`` rotation and the
hard-wired CFG guidance-rescale are intentionally handled here (not in the
transformer) so the transformer stays 5D-in / 5D-out.
"""

from __future__ import annotations

import math

import torch

import comfy.conds
import comfy.model_management
from comfy.model_base import BaseModel, ModelType, convert_tensor

from .model import JoyImageEditPlusTransformer3DModel, JoyImageTransformer3DModel


class JoyImage(BaseModel):
    # JoyImageEdit: 6D stacking + [last, first, ...] rotation, plus hard-wired guidance rescale,
    # are deliberately handled HERE (not in the transformer) so the transformer stays 5D-in / 5D-out.
    def __init__(self, model_config, model_type=ModelType.FLOW, device=None):
        super().__init__(model_config, model_type, device=device, unet_model=JoyImageTransformer3DModel)
        self.memory_usage_factor_conds = ("ref_latents",)

    def load_model_weights(self, sd, unet_prefix="", assign=False):
        """Accept both original and Diffusers-style JoyImage attention keys."""
        attention_suffixes = (
            "img_attn_qkv.", "img_attn_q_norm.", "img_attn_k_norm.", "img_attn_proj.",
            "txt_attn_qkv.", "txt_attn_q_norm.", "txt_attn_k_norm.", "txt_attn_proj.",
        )
        block_prefix = f"{unet_prefix}double_blocks."
        for key in list(sd.keys()):
            if not key.startswith(block_prefix) or ".attn." in key:
                continue
            for suffix in attention_suffixes:
                marker = f".{suffix}"
                if marker in key:
                    remapped_key = key.replace(marker, f".attn.{suffix}")
                    if remapped_key not in sd:
                        sd[remapped_key] = sd[key]
                    del sd[key]
                    break
        return BaseModel.load_model_weights(self, sd, unet_prefix, assign=assign)

    @staticmethod
    def _guidance_rescale_cfg(args):
        # CFG combine + per-row L2 rescale in eps-space (guidance rescale).
        cond = args["cond"]
        uncond = args["uncond"]
        cond_scale = args["cond_scale"]
        comb = uncond + cond_scale * (cond - uncond)
        cond_norm = torch.norm(cond, dim=1, keepdim=True)
        comb_norm = torch.norm(comb, dim=1, keepdim=True)
        return comb * (cond_norm / comb_norm.clamp_min(1e-6))

    def _ensure_guidance_rescale_installed(self):
        # Self-install the hard-wired guidance rescale once the patcher binds (sd.py doesn't expose a hook
        # for this; doing it here keeps the edit confined to model_base.py). Idempotent; refuses to install
        # if a different sampler_cfg_function is already present (e.g. a CFGNorm node) so the user's
        # override does not silently shadow JoyImage's required rescale.
        patcher = self.current_patcher
        if patcher is None:
            return
        existing = patcher.model_options.get("sampler_cfg_function", None)
        if existing is JoyImage._guidance_rescale_cfg:
            return
        if existing is not None:
            raise RuntimeError(
                "JoyImage requires its built-in CFG guidance-rescale function "
                "(comb * cond_norm / comb_norm); an external sampler_cfg_function "
                "(e.g. CFGNorm) is already installed and would override it. "
                "Remove the external function before sampling JoyImage."
            )
        patcher.set_model_sampler_cfg_function(JoyImage._guidance_rescale_cfg)

    def extra_conds(self, **kwargs):
        out = super().extra_conds(**kwargs)
        cross_attn = kwargs.get("cross_attn", None)
        if cross_attn is not None:
            out['c_crossattn'] = comfy.conds.CONDRegular(cross_attn)
        ref_latents = kwargs.get("reference_latents", None)
        if ref_latents is None or len(ref_latents) == 0:
            raise ValueError(
                "JoyImageEdit is an edit model: every conditioning (positive AND negative) must carry "
                "reference_latents. Connect the same image+vae into both TextEncodeJoyImageEdit nodes. "
                "Empty negative prompts still need image+vae wired."
            )
        latents = []
        for lat in ref_latents:
            latents.append(self.process_latent_in(lat))
        out['ref_latents'] = comfy.conds.CONDList(latents)
        return out

    def extra_conds_shapes(self, **kwargs):
        out = {}
        ref_latents = kwargs.get("reference_latents", None)
        if ref_latents is not None:
            out['ref_latents'] = list([1, 16, sum(map(lambda a: math.prod(a.size()), ref_latents)) // 16])
        return out

    def _apply_model(self, x, t, c_concat=None, c_crossattn=None, control=None, transformer_options={}, **kwargs):
        # 6D stacking + [last, first, ...] rotation: bring noise (5D x) and the ref_latents (CONDList -> list)
        # into a single 5D tensor (B, C, n*T, H, W) where slot 0 along T is the noise after rotation.
        if c_concat is not None:
            raise ValueError("JoyImage does not support c_concat / noise_concat conditioning")
        self._ensure_guidance_rescale_installed()
        sigma = t
        xc = self.model_sampling.calculate_input(sigma, x)
        context = c_crossattn
        dtype = self.get_dtype_inference()
        xc = xc.to(dtype)
        device = xc.device
        t_in = self.model_sampling.timestep(t).float()
        if context is not None:
            context = comfy.model_management.cast_to_device(context, device, dtype)

        extra_conds = {}
        for o in kwargs:
            extra = kwargs[o]
            if hasattr(extra, "dtype"):
                extra = convert_tensor(extra, dtype, device)
            elif isinstance(extra, list):
                ex = []
                for ext in extra:
                    ex.append(convert_tensor(ext, dtype, device))
                extra = ex
            extra_conds[o] = extra

        ref_latents = extra_conds.pop("ref_latents", None)
        if ref_latents is None or len(ref_latents) == 0:
            raise ValueError("JoyImageEdit forward requires ref_latents; got none.")

        # Build 6D (B, n, C, T, H, W) with refs first then noise, then rotate
        # [last, first, ...] so the noise moves to the front, and reshape to 5D (B, C, n*T, H, W).
        b, c, t_noise, h, w = xc.shape
        ref_5d = []
        for r in ref_latents:
            if r.shape[-3:] != xc.shape[-3:]:
                raise ValueError(
                    "JoyImageEdit: reference latent spatial/temporal shape {} must match noise {}.".format(
                        tuple(r.shape), tuple(xc.shape)
                    )
                )
            ref_5d.append(r.to(device=device, dtype=dtype))
        stacked = torch.stack([*ref_5d, xc], dim=1)  # (B, n, C, T, H, W)
        n = stacked.shape[1]
        rotated = torch.cat([stacked[:, -1:], stacked[:, :-1]], dim=1)  # noise -> front
        flat = rotated.permute(0, 2, 1, 3, 4, 5).reshape(b, c, n * t_noise, h, w)

        if control is not None:
            raise ValueError("JoyImageEdit: control (ControlNet) is not supported by the transformer.")

        # The transformer's forward signature is (hidden_states, timestep, encoder_hidden_states); it does
        # not accept control/_options/extra_conds. Pass context positionally; the text-encoder
        # output IS what's threaded into encoder_hidden_states.
        if extra_conds:
            raise ValueError("JoyImageEdit: unexpected extra_conds keys {} reached the transformer.".format(list(extra_conds.keys())))

        model_output = self.diffusion_model(flat, t_in, context)

        # After the rotation noise sat at slot 0; pluck it back out from the n*T axis.
        c_out = model_output.shape[1]
        out_6d = model_output.reshape(b, c_out, n, t_noise, h, w)
        noise_pred = out_6d[:, :, 0]  # (B, C, T, H, W)

        return self.model_sampling.calculate_denoised(sigma, noise_pred.float(), x)


class JoyImagePlus(JoyImage):
    """Comfy sampler wrapper for JoyAI-Image-Edit-Plus.

    The Plus checkpoint takes a padded sequence of independently patchified
    target/reference latents.  Comfy's normal sampler only evolves the target
    latent, so the clean references are rebuilt for every model evaluation.
    That is equivalent to the upstream pipeline restoring them at every step,
    while keeping the operation confined to this custom node.
    """

    _ATTENTION_SUFFIXES = (
        "img_attn_qkv.",
        "img_attn_q_norm.",
        "img_attn_k_norm.",
        "img_attn_proj.",
        "txt_attn_qkv.",
        "txt_attn_q_norm.",
        "txt_attn_k_norm.",
        "txt_attn_proj.",
    )

    def __init__(self, model_config, model_type=ModelType.FLOW, device=None):
        BaseModel.__init__(
            self,
            model_config,
            model_type,
            device=device,
            unet_model=JoyImageEditPlusTransformer3DModel,
        )
        self.memory_usage_factor_conds = ("ref_latents",)

    def load_model_weights(self, sd, unet_prefix="", assign=False):
        """Accept the official Plus checkpoint layout as well as Diffusers layout.

        The original checkpoint keeps attention weights directly under each
        ``double_blocks.<n>`` module.  The Comfy transformer nests the same
        weights in ``.attn``.  Diffusers' conversion script performs this exact
        key move, so doing it here means a user does not need to rewrite a
        16B checkpoint merely to use the custom node.
        """
        block_prefix = f"{unet_prefix}double_blocks."
        for key in list(sd.keys()):
            if not key.startswith(block_prefix) or ".attn." in key:
                continue
            for suffix in self._ATTENTION_SUFFIXES:
                marker = f".{suffix}"
                if marker in key:
                    remapped_key = key.replace(marker, f".attn.{suffix}")
                    if remapped_key not in sd:
                        sd[remapped_key] = sd[key]
                    del sd[key]
                    break
        return BaseModel.load_model_weights(self, sd, unet_prefix, assign=assign)

    def extra_conds(self, **kwargs):
        out = BaseModel.extra_conds(self, **kwargs)
        cross_attn = kwargs.get("cross_attn", None)
        if cross_attn is not None:
            # Keep text embeddings and their masks in lock-step during CFG
            # batching. CONDCrossAttn would repeat shorter token sequences,
            # which is invalid when an explicit token mask is present.
            out["c_crossattn"] = comfy.conds.CONDRegular(cross_attn)

        attention_mask = kwargs.get("attention_mask", None)
        if attention_mask is not None:
            out["attention_mask"] = comfy.conds.CONDRegular(attention_mask)

        ref_latents = kwargs.get("reference_latents", None)
        if ref_latents is None or len(ref_latents) == 0:
            raise ValueError(
                "JoyImageEditPlus is an edit model: every conditioning (positive AND negative) "
                "must contain at least one reference latent. Connect the same references and VAE "
                "to both TextEncodeJoyImageEditPlus nodes."
            )
        latents = []
        for latent in ref_latents:
            if latent.ndim == 4:
                latent = latent.unsqueeze(2)
            if latent.ndim != 5:
                raise ValueError(
                    "JoyImageEditPlus reference latents must be [batch, channels, frames, height, width]."
                )
            latents.append(self.process_latent_in(latent))
        out["ref_latents"] = comfy.conds.CONDList(latents)
        return out

    def extra_conds_shapes(self, **kwargs):
        out = {}
        ref_latents = kwargs.get("reference_latents", None)
        if ref_latents is not None:
            out["ref_latents"] = [
                1,
                16,
                sum(math.prod(latent.size()) for latent in ref_latents) // 16,
            ]
        return out

    @staticmethod
    def _as_5d(latent: torch.Tensor, name: str) -> torch.Tensor:
        if latent.ndim == 4:
            latent = latent.unsqueeze(2)
        if latent.ndim != 5:
            raise ValueError(
                f"JoyImageEditPlus {name} must be [batch, channels, frames, height, width], "
                f"got shape {tuple(latent.shape)}."
            )
        return latent

    @staticmethod
    def _patchify(latent: torch.Tensor, patch_size: tuple[int, int, int]):
        """Return ``[B, N, C, pt, ph, pw]`` patches and their ``(t,h,w)`` grid."""
        latent = JoyImagePlus._as_5d(latent, "latent")
        batch, channels, frames, height, width = latent.shape
        pt, ph, pw = patch_size
        if frames % pt or height % ph or width % pw:
            raise ValueError(
                "JoyImageEditPlus latent shape {} is not divisible by patch size {}. "
                "Use the node's bucketed image output to create the sampling latent."
                .format(tuple(latent.shape), patch_size)
            )
        grid_t, grid_h, grid_w = frames // pt, height // ph, width // pw
        patches = latent.reshape(batch, channels, grid_t, pt, grid_h, ph, grid_w, pw)
        patches = patches.permute(0, 2, 4, 6, 1, 3, 5, 7)
        return patches.reshape(batch, grid_t * grid_h * grid_w, channels, pt, ph, pw), (grid_t, grid_h, grid_w)

    @staticmethod
    def _unpatchify(
        patches: torch.Tensor,
        shape: tuple[int, int, int],
    ) -> torch.Tensor:
        """Restore a target's ``[B, C, T, H, W]`` latent from model patches."""
        batch, count, channels, pt, ph, pw = patches.shape
        grid_t, grid_h, grid_w = shape
        expected = grid_t * grid_h * grid_w
        if count != expected:
            raise ValueError(f"Expected {expected} target patches, got {count}.")
        patches = patches.reshape(batch, grid_t, grid_h, grid_w, channels, pt, ph, pw)
        patches = patches.permute(0, 4, 1, 5, 2, 6, 3, 7)
        return patches.reshape(batch, channels, grid_t * pt, grid_h * ph, grid_w * pw)

    def _apply_model(self, x, t, c_concat=None, c_crossattn=None, control=None, transformer_options={}, **kwargs):
        if c_concat is not None:
            raise ValueError("JoyImageEditPlus does not support c_concat / noise_concat conditioning.")
        if control is not None:
            raise ValueError("JoyImageEditPlus does not support ControlNet conditioning.")
        self._ensure_guidance_rescale_installed()

        sigma = t
        xc = self._as_5d(self.model_sampling.calculate_input(sigma, x), "sampling latent")
        dtype = self.get_dtype_inference()
        device = xc.device
        xc = xc.to(dtype)
        timestep = self.model_sampling.timestep(t).float()
        context = c_crossattn
        if context is None:
            raise ValueError("JoyImageEditPlus requires Qwen3-VL text conditioning.")
        context = comfy.model_management.cast_to_device(context, device, dtype)

        extra_conds = {}
        for name, extra in kwargs.items():
            if hasattr(extra, "dtype"):
                extra = convert_tensor(extra, dtype, device)
            elif isinstance(extra, list):
                extra = [convert_tensor(value, dtype, device) for value in extra]
            extra_conds[name] = extra

        reference_latents = extra_conds.pop("ref_latents", None)
        attention_mask = extra_conds.pop("attention_mask", None)
        if extra_conds:
            raise ValueError(
                "JoyImageEditPlus received unsupported extra conditioning keys {}."
                .format(list(extra_conds.keys()))
            )
        if reference_latents is None or len(reference_latents) == 0:
            raise ValueError("JoyImageEditPlus forward requires at least one reference latent.")

        patch_size = tuple(self.diffusion_model.patch_size)
        target_patches, target_shape = self._patchify(xc, patch_size)
        batch_size = target_patches.shape[0]
        sample_patches = []
        shape_list = []
        for batch_index in range(batch_size):
            components = [target_patches[batch_index:batch_index + 1]]
            component_shapes = [target_shape]
            for reference_index, reference in enumerate(reference_latents, start=1):
                reference = self._as_5d(reference, f"reference latent {reference_index}")
                if reference.shape[0] == 1 and batch_size > 1:
                    reference = reference.expand(batch_size, *reference.shape[1:])
                if reference.shape[0] != batch_size:
                    raise ValueError(
                        f"JoyImageEditPlus reference {reference_index} has batch {reference.shape[0]}, "
                        f"but sampling batch is {batch_size}."
                    )
                reference_patches, reference_shape = self._patchify(reference.to(device=device, dtype=dtype), patch_size)
                components.append(reference_patches[batch_index:batch_index + 1])
                component_shapes.append(reference_shape)
            sample_patches.append(torch.cat(components, dim=1))
            shape_list.append(component_shapes)

        max_patches = max(patches.shape[1] for patches in sample_patches)
        padded_patches = torch.zeros(
            batch_size,
            max_patches,
            *sample_patches[0].shape[2:],
            device=device,
            dtype=dtype,
        )
        for batch_index, patches in enumerate(sample_patches):
            padded_patches[batch_index, :patches.shape[1]] = patches[0]

        if attention_mask is not None:
            attention_mask = attention_mask.to(device=device)

        patch_prediction = self.diffusion_model(
            padded_patches,
            timestep,
            context,
            encoder_hidden_states_mask=attention_mask,
            shape_list=shape_list,
        )
        target_count = target_patches.shape[1]
        noise_pred = self._unpatchify(patch_prediction[:, :target_count], target_shape)
        return self.model_sampling.calculate_denoised(sigma, noise_pred.float(), x)
