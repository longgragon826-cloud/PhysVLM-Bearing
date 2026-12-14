"""Native Qwen3-VL ViT visual encoder feature extractor for CWT spectrograms."""

from __future__ import annotations

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor


class Qwen3VLVisionExtractor:
    """
    Loads ONLY the native Qwen3-VL vision encoder + processor to extract
    spatially-aware time & frequency visual tokens [N, 16, 2048] from CWT images.
    """

    def __init__(
        self,
        model_root: str,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype
        self.processor = AutoProcessor.from_pretrained(model_root, local_files_only=True)
        full_vlm = AutoModelForImageTextToText.from_pretrained(
            model_root, local_files_only=True, dtype=dtype
        )
        self.visual = full_vlm.model.visual.to(self.device).eval()
        for param in self.visual.parameters():
            param.requires_grad = False
        del full_vlm
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    @torch.no_grad()
    def extract_rgb_batch(
        self, rgb_images: "np.ndarray", batch_size: int = 64
    ) -> torch.Tensor:
        """
        Args:
            rgb_images: uint8 array of shape [N, 128, 128, 3]
        Returns:
            float16 tensor of shape [N, 16, 2048]:
                [:, 0:8, :]  = 8 time-column pooled ViT tokens (aligned with 1D segments)
                [:, 8:16, :] = 8 frequency-row pooled ViT tokens (CWT scale profile)
        """
        total = len(rgb_images)
        out_tokens = torch.empty((total, 16, 2048), dtype=torch.float16)

        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            pil_list = [Image.fromarray(rgb_images[i], mode="RGB") for i in range(start, end)]
            inputs = self.processor.image_processor(images=pil_list, return_tensors="pt")
            pv = inputs["pixel_values"].to(self.device, dtype=self.dtype)
            grid = inputs["image_grid_thw"].to(self.device)

            image_embeds, _ = self.visual(pv, grid_thw=grid)
            # 128x128 CWT -> grid_thw=[1, 16, 16] -> 2x2 merge -> [B, 8, 8, 2048]
            bs = end - start
            spatial = image_embeds.view(bs, 8, 8, 2048)
            # Combine mean + max pooling along orthogonal axes to keep sharp ridges
            time_tokens = 0.5 * spatial.mean(dim=1) + 0.5 * spatial.amax(dim=1)  # [B, 8, 2048]
            freq_tokens = 0.5 * spatial.mean(dim=2) + 0.5 * spatial.amax(dim=2)  # [B, 8, 2048]
            out_tokens[start:end] = torch.cat([time_tokens, freq_tokens], dim=1).to(
                torch.float16
            ).cpu()

        return out_tokens
