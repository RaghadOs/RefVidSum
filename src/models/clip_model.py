"""Fashion-CLIP model wrapper."""

import torch
from transformers import CLIPProcessor, CLIPModel


class FashionCLIPModel:
    """Fashion-CLIP for image-text embeddings."""
    
    def __init__(self, model_name: str, device: str = "cuda", cache_dir: str = None):
        """Initialize Fashion-CLIP model.
        
        Args:
            model_name: HuggingFace model name
            device: Device to use (cuda/cpu)
            cache_dir: Cache directory for models
        """
        self.device = device
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.processor = CLIPProcessor.from_pretrained(model_name, cache_dir=cache_dir)
        self.model = CLIPModel.from_pretrained(
            model_name,
            torch_dtype=dtype,
            cache_dir=cache_dir
        ).to(device)
        self.model.eval()
