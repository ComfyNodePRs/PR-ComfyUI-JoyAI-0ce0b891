# ComfyUI-JoyAI

Run **JoyAI-Image-Edit** and **JoyAI-Image-Edit-Plus** (JD's 16B Multimodal
Diffusion Transformer + 8B Qwen3-VL MLLM) in ComfyUI as self-contained custom
nodes — **no patching of core ComfyUI required**.

This packages the [native integration PR](https://github.com/Comfy-Org/ComfyUI/pull/14428)
as additive, idempotent hooks installed at extension load, so you can test
JoyAI-Image-Edit today without installing a ComfyUI fork. When the PR merges,
remove this node and use the built-in nodes.

## How it works (no core edits)

At import the extension:

| Hook | Mechanism |
| --- | --- |
| `comfy.model_detection.detect_unet_config` | wrapped — the JoyImage marker keys (`double_blocks.0.attn.img_attn_qkv`, `condition_embedder.time_embedder.*`, 5D `img_in`) are matched first and routed to the JoyImage model wrapper |
| `comfy.sd.load_text_encoder_state_dicts` | wrapped — a raw‑HF Qwen3‑VL‑8B encoder loaded with the default CLIP type is routed to the JoyImage text encoder (templates + system‑prompt strip + multimodal handling) |
| `CLIPLoader` dropdown | `"joyimage"` appended (cosmetic; it resolves to the default type, which the load hook keys off) |
| `comfy.supported_models.models` | `JoyImage` and `JoyImagePlus` inserted |

Everything reusable is reused: the **VAE** is the stock Wan 2.1 VAE, the
**latent format** is `latent_formats.Wan21` (16 channels), the **text encoder**
is the stock `comfy.text_encoders.qwen3vl` Qwen3‑VL‑8B stack, and sampling uses
the standard `ModelType.FLOW`. The only genuinely new code is the JoyImage MMDiT
(`joyimage/integration/model.py`) and the thin model/TE wrappers — all vendored
verbatim from the native PR.

## Install

```
git clone https://github.com/Nynxz/ComfyUI-JoyAI ComfyUI/custom_nodes/ComfyUI-JoyAI
```

No extra Python dependencies.

## Weights

JoyAI ships **ComfyUI-native** single-file weights — no conversion needed. Get
them from
[`jdopensource/JoyAI-Image-Edit-ComfyUI`](https://huggingface.co/jdopensource/JoyAI-Image-Edit-ComfyUI)
and place each component in the standard folders:

| File | ComfyUI folder |
| --- | --- |
| JoyImage transformer (`diffusion_models/`) | `models/diffusion_models/` |
| Qwen3-VL-8B text encoder (`text_encoders/`) | `models/text_encoders/` |
| Wan 2.1 VAE (`vae/`) | `models/vae/` |

For **Edit Plus**, reuse the Qwen3-VL-8B encoder and Wan 2.1 VAE already used
by a working base Edit workflow. Only the Plus **transformer** is new. The
Diffusers release splits it into seven safetensors shards.

Fastest path: use **Load JoyImage Edit Plus Diffusers Model** and point `path`
at one of:

- the `JoyAI-Image-Edit-Plus-Diffusers/` directory;
- its `transformer/` directory;
- `transformer/diffusion_pytorch_model.safetensors.index.json`.

This reads the shards directly. It still loads the ~30 GB transformer at model
load time, but it does not create a second merged checkpoint file.

Optional path: pack the transformer index into one ComfyUI diffusion model file
with the streaming tool (it copies bytes and does not load the 32 GB model into
RAM):

```bash
ComfyUI/.venv/bin/python custom_node/ComfyUI-JoyAI/tools/pack_diffusers_safetensors.py \
  --index /path/to/JoyAI-Image-Edit-Plus-Diffusers/transformer/diffusion_pytorch_model.safetensors.index.json \
  --output /path/to/ComfyUI/models/diffusion_models/JoyAI-Image-Edit-Plus.safetensors
```

The packed-file loader accepts the original official checkpoint layout (flat
attention keys) as well as this packed Diffusers-style state dict.

### Why Plus has its own loader

The base and Plus checkpoints intentionally have the same tensor names and
shapes. Consequently, a generic model loader cannot infer the model variant
from weights alone. If the Plus checkpoint carries identifying safetensors
metadata it is auto-routed; otherwise use **Load JoyImage Edit Plus Model** for
a single-file checkpoint, or **Load JoyImage Edit Plus Diffusers Model** for the
official sharded Diffusers folder. Both select the Plus wrapper in memory and
never rewrite the checkpoint.

## Workflow

JoyAI-Image-Edit is an **edit** model: it conditions on a reference image, and
every conditioning (positive **and** negative) must carry that reference.

Stock nodes:

1. **Load Diffusion Model** → JoyImage transformer (auto-detected as `joyimage`).
2. **Load CLIP** → Qwen3-VL-8B encoder, type **joyimage**.
3. **Load VAE** → Wan 2.1 VAE.
4. **Load Image** → the image to edit.
5. **TextEncodeJoyImageEdit** ×2 (this node) — one for the positive prompt, one
   for the negative. Wire the **same** image + vae into **both**. (An empty
   negative prompt still needs the image + vae connected.)
6. Size the sampling latent to the edit: take the **image** output of the
   positive `TextEncodeJoyImageEdit` → **VAE Encode** → use as the KSampler
   `latent_image` with `denoise = 1.0`. (The node buckets the image to JoyImage's
   aspect grid, so the reference latent and the sampling latent share that size —
   required, since the model stacks them.)
7. **KSampler** → **VAE Decode** → **Save Image**.

The model installs its own required CFG guidance-rescale at sample time, so do
not add a `CFGNorm`/`sampler_cfg_function` node (it will be rejected rather than
silently override the model's rescale).

## Edit Plus workflow

Edit Plus accepts **one to five** references, and each one is bucketed and
VAE-encoded independently. It is not compatible with the original model's
single-reference temporal-stack workflow.

1. **Load JoyImage Edit Plus Diffusers Model** → point it at the official
   Diffusers transformer folder/index. If you packed a single `.safetensors`
   file instead, use **Load JoyImage Edit Plus Model**.
2. **Load CLIP** → Qwen3-VL-8B, type **joyimage**; load the Wan 2.1 VAE.
3. **Text Encode JoyImage Edit Plus** ×2 — connect the same 1–5 references and
   VAE to the positive and negative nodes. The image sockets' order is semantic:
   `image1` through `image5` map to the corresponding Qwen visual blocks and
   reference-latent sequence.
4. The node's `target_image` is the independently bucketed **last** reference,
   matching the upstream Plus pipeline's default output size. Send it through
   **VAE Encode** and use that latent as KSampler's `latent_image` with
   `denoise = 1.0`.
5. **KSampler** → **VAE Decode** → **Save Image**.

The sampler re-inserts the clean reference patches on every diffusion call,
which is the ComfyUI equivalent of the upstream pipeline restoring reference
patches after each scheduler step. Do not connect ControlNet or a custom
sampler CFG function to either JoyAI variant.

## Nodes

- **TextEncodeJoyImageEdit** — buckets + encodes the prompt with the reference
  image and attaches the reference latent to the conditioning.
- **LoadJoyImageEditPlusModel** — explicitly loads an Edit Plus transformer
  when it cannot be identified from checkpoint metadata.
- **TextEncodeJoyImageEditPlus** — accepts 1–5 references, independently
  buckets/encodes each, and returns the last bucketed image for the sampling
  latent.

## Layout

```
ComfyUI-JoyAI/
├── __init__.py                       ComfyExtension entrypoint (register + nodes)
├── joyimage/
│   ├── integration/
│   │   ├── register.py               idempotent hook installation
│   │   ├── detection.py              detect_unet_config wrapper
│   │   ├── clip.py                   load_text_encoder_state_dicts wrapper + dropdown
│   │   ├── model.py                  JoyImageTransformer3DModel (the MMDiT)
│   │   ├── model_base.py             JoyImage BaseModel wrapper (ref-latent stacking)
│   │   ├── text_encoder.py           Qwen3-VL-8B JoyImage text encoder
│   │   └── supported.py              JoyImage supported-models entry
│   └── nodes/                        base and Plus text encoders + Plus model loader
└── pyproject.toml
```

## Credits

JoyAI-Image-Edit by [JD (jd-opensource)](https://github.com/jd-opensource/JoyAI-Image)
(Apache 2.0). The ComfyUI integration code is vendored from
[Comfy-Org/ComfyUI#14428](https://github.com/Comfy-Org/ComfyUI/pull/14428).
