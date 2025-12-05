"""BLIP captioning model wrapper."""

import torch
from transformers import BlipProcessor, BlipForConditionalGeneration
from typing import List
from PIL import Image


class CaptionModel:
    """BLIP image captioning model."""
    
    def __init__(self, model_name: str, device: str = "cuda", cache_dir: str = None):
        """Initialize BLIP model.
        
        Args:
            model_name: HuggingFace model name
            device: Device to use (cuda/cpu)
            cache_dir: Cache directory for models
        """
        self.device = device
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.processor = BlipProcessor.from_pretrained(model_name, cache_dir=cache_dir)
        self.model = BlipForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=dtype,
            cache_dir=cache_dir
        ).to(device)
    
    @torch.no_grad()
    def caption_frames(self, frames: List[Image.Image], max_new_tokens: int = 30, batch_size: int = 8) -> List[str]:
        """Generate captions for a list of frames.
        
        Args:
            frames: List of PIL images
            max_new_tokens: Maximum tokens to generate
            batch_size: Batch size for processing
            
        Returns:
            List of caption strings
        """
        captions = []
        for i in range(0, len(frames), batch_size):
            batch = frames[i:i+batch_size]
            inputs = self.processor(images=batch, return_tensors="pt", padding=True).to(self.device)
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
            caps = self.processor.tokenizer.batch_decode(out, skip_special_tokens=True)
            captions.extend([c.strip() for c in caps])
        return captions
