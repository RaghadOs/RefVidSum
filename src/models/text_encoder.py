"""STELLA text encoder wrapper."""

from sentence_transformers import SentenceTransformer


class STELLAEncoder:
    """STELLA sentence transformer for text embeddings."""
    
    def __init__(self, model_name: str, device: str = "cuda", cache_dir: str = None):
        """Initialize STELLA model.
        
        Args:
            model_name: HuggingFace model name
            device: Device to use (cuda/cpu)
            cache_dir: Cache directory for models
        """
        self.model = SentenceTransformer(
            model_name,
            trust_remote_code=True,
            device=device,
            cache_folder=cache_dir,
            config_kwargs={
                "use_memory_efficient_attention": False,
                "unpad_inputs": False,
            },
        )
