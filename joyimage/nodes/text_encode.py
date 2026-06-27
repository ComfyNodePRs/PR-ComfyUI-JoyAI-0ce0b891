"""JoyAI-Image-Edit conditioning nodes.

  * ``TextEncodeJoyImageEdit`` — single-reference Edit. Vendored from the ComfyUI
    native integration PR (Comfy-Org/ComfyUI#14428).
  * ``TextEncodeJoyImageEditPlus`` — Edit Plus, 1–5 references via a single
    auto-growing ``image`` input (``io.Autogrow``), each independently bucketed.

Both bucket each input image to JoyImage's aspect-ratio grid, encode the prompt
with the image(s) via the Qwen3-VL-8B encoder, VAE-encode the resized image(s) as
reference latent(s), and attach them to the conditioning. Wire either for BOTH the
positive and negative prompt — the edit model requires every conditioning to carry
a reference latent.
"""

import comfy.utils
import node_helpers
from comfy_api.latest import io


# fmt: off
BUCKETS_1024 = [
    (512, 1792), (512, 1856), (512, 1920), (512, 1984), (512, 2048),
    (576, 1600), (576, 1664), (576, 1728), (576, 1792),
    (640, 1472), (640, 1536), (640, 1600),
    (704, 1344), (704, 1408), (704, 1472),
    (768, 1216), (768, 1280), (768, 1344),
    (832, 1152), (832, 1216),
    (896, 1088), (896, 1152),
    (960, 1024), (960, 1088),
    (1024, 960), (1024, 1024),
    (1088, 896), (1088, 960),
    (1152, 832), (1152, 896),
    (1216, 768), (1216, 832),
    (1280, 768),
    (1344, 704), (1344, 768),
    (1408, 704),
    (1472, 640), (1472, 704),
    (1536, 640),
    (1600, 576), (1600, 640),
    (1664, 576),
    (1728, 576),
    (1792, 512), (1792, 576),
    (1856, 512),
    (1920, 512),
    (1984, 512),
    (2048, 512),
]
# fmt: on

_JOYIMAGE_PLUS_TEMPLATE = (
    "<|im_start|>system\n \\nDescribe the image by detailing the color, shape, size, texture, "
    "quantity, text, spatial relationships of the objects and background:<|im_end|>\n"
    "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
)
_VISION_BLOCK = "<|vision_start|><|image_pad|><|vision_end|>"


def _find_best_bucket(height: int, width: int) -> tuple[int, int]:
    target_ratio = height / width
    return min(BUCKETS_1024, key=lambda hw: abs(hw[0] / hw[1] - target_ratio))


def _bucket_image(image, image_name: str):
    """Center-crop one reference onto JoyAI's trained 1024 bucket grid."""
    if image.shape[0] != 1:
        raise ValueError(
            f"{image_name} must contain exactly one image; JoyAI image editing does not support "
            "a batched reference input. Use one workflow execution per edit."
        )
    samples = image.movedim(-1, 1)
    src_h, src_w = samples.shape[2], samples.shape[3]
    bucket_h, bucket_w = _find_best_bucket(src_h, src_w)
    resized = comfy.utils.common_upscale(samples, bucket_w, bucket_h, "bilinear", "center")
    return resized.movedim(1, -1)[:, :, :, :3]


class TextEncodeJoyImageEdit(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="TextEncodeJoyImageEdit",
            category="advanced/conditioning",
            inputs=[
                io.Clip.Input("clip"),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True),
                io.Vae.Input("vae"),
                io.Image.Input("image"),
            ],
            outputs=[
                io.Conditioning.Output(),
                io.Image.Output(display_name="image"),
            ],
        )

    @classmethod
    def execute(cls, clip, prompt, vae, image) -> io.NodeOutput:
        resized_image = _bucket_image(image, "image")

        tokens = clip.tokenize(prompt, images=[resized_image])
        conditioning = clip.encode_from_tokens_scheduled(tokens)

        ref_latent = vae.encode(resized_image)
        conditioning = node_helpers.conditioning_set_values(conditioning, {"reference_latents": [ref_latent]}, append=True)

        return io.NodeOutput(conditioning, resized_image)


class TextEncodeJoyImageEditPlus(io.ComfyNode):
    """Encode 1–5 independently bucketed references for JoyAI Edit Plus."""

    MAX_IMAGES = 5

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="TextEncodeJoyImageEditPlus",
            display_name="Text Encode JoyImage Edit Plus",
            category="advanced/conditioning",
            inputs=[
                io.Clip.Input("clip"),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True),
                io.Vae.Input("vae"),
                # One auto-growing image socket: connect image1 and a fresh image2
                # appears, up to 5. Order is semantic — image1…image5 map to the
                # Qwen visual blocks and the reference-latent sequence in order.
                io.Autogrow.Input(
                    "images",
                    template=io.Autogrow.TemplateNames(
                        io.Image.Input("image"),
                        names=[f"image{i}" for i in range(1, cls.MAX_IMAGES + 1)],
                        min=1,
                    ),
                    tooltip="1–5 reference images, each independently bucketed to its own aspect-ratio bucket.",
                ),
            ],
            outputs=[
                io.Conditioning.Output(),
                io.Image.Output(display_name="target_image"),
            ],
        )

    @classmethod
    def execute(cls, clip, prompt, vae, images: io.Autogrow.Type) -> io.NodeOutput:
        # Autogrow delivers only the connected sockets; iterate the template names
        # in order so image1…image5 keep their semantic reference order.
        sources = [
            images[name]
            for i in range(1, cls.MAX_IMAGES + 1)
            if (name := f"image{i}") in images and images[name] is not None
        ]
        if not sources:
            raise ValueError("JoyImageEditPlus requires at least one reference image.")

        references = [
            _bucket_image(image, f"image{index}")
            for index, image in enumerate(sources, start=1)
        ]
        # Match the upstream Diffusers Plus prompt layout: system prompt, then
        # a user block containing one visual token per reference followed by the
        # edit instruction. Pass only the user-block contents here; the tokenizer
        # applies the template and then strips JoyAI's 34-token system prefix.
        formatted_prompt = f"{_VISION_BLOCK * len(references)}{prompt}"
        tokens = clip.tokenize(
            formatted_prompt,
            images=references,
            llama_template=_JOYIMAGE_PLUS_TEMPLATE,
        )
        conditioning = clip.encode_from_tokens_scheduled(tokens)
        reference_latents = [vae.encode(image) for image in references]
        conditioning = node_helpers.conditioning_set_values(
            conditioning,
            {"reference_latents": reference_latents},
            append=True,
        )

        # The upstream Plus pipeline defaults its output size to the final
        # reference. Expose that exact bucketed image for VAE Encode -> KSampler.
        return io.NodeOutput(conditioning, references[-1])
