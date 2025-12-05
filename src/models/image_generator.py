"""Stable Diffusion wrapper for reference image generation."""

import os
import torch
import numpy as np
from PIL import Image
from diffusers import StableDiffusionPipeline


class ImageGenerator:
    """Stable Diffusion image generator."""
    
    def __init__(self, model_name: str, device: str = "cuda", cache_dir: str = None):
        """Initialize Stable Diffusion pipeline.
        
        Args:
            model_name: HuggingFace model name
            device: Device to use (cuda/cpu)
            cache_dir: Cache directory for models (None = use HF default)
        """
        self.device = device
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.pipeline = StableDiffusionPipeline.from_pretrained(
            model_name,
            torch_dtype=dtype,
            cache_dir=cache_dir
        )
        if device == "cuda":
            self.pipeline = self.pipeline.to("cuda")
            self.pipeline.enable_attention_slicing()
    
    @torch.no_grad()
    def generate_reference_images_best(
        self,
        clip_processor,
        clip_model,
        prompt_text: str,
        num_images: int = 6,
        steps: int = 28,
        guidance: float = 7.0,
        height: int = 512,
        width: int = 512,
        negative_prompt: str = "blurry, low quality, watermark, artifacts",
        seed: int = 123,
        out_dir: str = "ref_images",
        filename_prefix: str = "ref"
    ):
        """Generate reference images and select best based on CLIP similarity.
        
        Args:
            clip_processor: CLIP processor for scoring
            clip_model: CLIP model for scoring
            prompt_text: Text prompt for image generation
            num_images: Number of images to generate
            steps: Number of diffusion steps
            guidance: Guidance scale
            height: Image height
            width: Image width
            negative_prompt: Negative prompt
            seed: Random seed
            out_dir: Output directory
            filename_prefix: Filename prefix
            
        Returns:
            Tuple of (best_img, best_path, all_paths, scores)
        """
        from src.embeddings import fclip_text_embedding, fclip_single_image_embedding
        
        os.makedirs(out_dir, exist_ok=True)
        gen = torch.Generator(device=str(self.pipeline.device)).manual_seed(seed)
        imgs = self.pipeline(
            prompt=[prompt_text] * num_images,
            negative_prompt=[negative_prompt] * num_images,
            height=height,
            width=width,
            guidance_scale=guidance,
            num_inference_steps=steps,
            generator=gen
        ).images
        
        text_emb = fclip_text_embedding(clip_processor, clip_model, prompt_text)
        scores = []
        for img in imgs:
            ie = fclip_single_image_embedding(clip_processor, clip_model, img)
            s = (text_emb @ ie.T).item()
            scores.append(s)
        
        paths = []
        for i, (img, s) in enumerate(zip(imgs, scores), 1):
            p = os.path.join(out_dir, f"{filename_prefix}_{i:02d}_score_{s:.4f}.png")
            img.save(p)
            paths.append(p)
        
        best_idx = int(np.argmax(scores))
        return imgs[best_idx], paths[best_idx], paths, scores
