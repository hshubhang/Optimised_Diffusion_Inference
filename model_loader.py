import os

import torch
from diffusers import AutoPipelineForText2Image

os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/root/.cache/torch_inductor"


class ModelLoader:
    """Loads SDXL Turbo and applies all inference optimizations."""

    DEFAULT_MODEL_ID = "stabilityai/sdxl-turbo"

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        dtype: torch.dtype = torch.float16,
        device: str = "cuda",
    ):
        self.model_id = model_id
        self.dtype = dtype
        self.device = device
        self.pipe = None

    # ── public API ────────────────────────────────────────────────────

    def load(self) -> AutoPipelineForText2Image:
        """Load the model, apply optimizations, and return the pipeline."""
        self._load_pretrained()
        self._apply_optimizations()
        return self.pipe

    # ── internals ─────────────────────────────────────────────────────

    def _load_pretrained(self):
        self.pipe = AutoPipelineForText2Image.from_pretrained(
            self.model_id,
            torch_dtype=self.dtype,
            variant="fp16",
        ).to(self.device)

    def _apply_optimizations(self):
        self._fuse_qkv()
        self._channels_last()
        self._compile()

    def _fuse_qkv(self):
        """Merge Q/K/V projection matrices for faster attention matmuls."""
        self.pipe.fuse_qkv_projections()

    def _channels_last(self):
        """Convert UNet and VAE to NHWC memory layout for faster convolutions."""
        self.pipe.unet.to(memory_format=torch.channels_last)
        self.pipe.vae.to(memory_format=torch.channels_last)

    def _compile(self):
        """JIT-compile UNet and VAE decoder with max-autotune kernels."""
        self._set_inductor_flags()
        self.pipe.unet = torch.compile(
            self.pipe.unet, mode="max-autotune", fullgraph=True
        )
        self.pipe.vae.decode = torch.compile(
            self.pipe.vae.decode, mode="max-autotune", fullgraph=True
        )

    @staticmethod
    def _set_inductor_flags():
        torch._inductor.config.conv_1x1_as_mm = True
        torch._inductor.config.coordinate_descent_tuning = True
        torch._inductor.config.epilogue_fusion = False
        torch._inductor.config.coordinate_descent_check_all_directions = True
