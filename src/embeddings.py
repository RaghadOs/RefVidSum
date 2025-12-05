"""Embeddings and similarity computation for CLIP and STELLA models."""

import torch
from PIL import Image
from typing import List


@torch.no_grad()
def fclip_image_embeddings(clip_processor, clip_model, images: List[Image.Image], batch_size: int = 16) -> torch.Tensor:
    """Compute CLIP image embeddings for a list of images.
    
    Args:
        clip_processor: CLIP processor
        clip_model: CLIP model
        images: List of PIL images
        batch_size: Batch size for processing
        
    Returns:
        Tensor of normalized embeddings (N, D)
    """
    embs = []
    for i in range(0, len(images), batch_size):
        batch = images[i:i+batch_size]
        inp = clip_processor(images=batch, return_tensors="pt", padding=True).to(clip_model.device)
        e = clip_model.get_image_features(**inp)
        e = e / e.norm(dim=-1, keepdim=True)
        embs.append(e)
    return torch.cat(embs, dim=0) if embs else torch.empty(0, device=clip_model.device)


@torch.no_grad()
def fclip_text_embedding(clip_processor, clip_model, text: str) -> torch.Tensor:
    """Compute CLIP text embedding for a single text string.
    
    Args:
        clip_processor: CLIP processor
        clip_model: CLIP model
        text: Input text
        
    Returns:
        Normalized embedding tensor (1, D)
    """
    inp = clip_processor(text=[text], return_tensors="pt", padding=True, truncation=True, max_length=77).to(clip_model.device)
    e = clip_model.get_text_features(**inp)
    return e / e.norm(dim=-1, keepdim=True)


@torch.no_grad()
def fclip_single_image_embedding(clip_processor, clip_model, img: Image.Image) -> torch.Tensor:
    """Compute CLIP embedding for a single image.
    
    Args:
        clip_processor: CLIP processor
        clip_model: CLIP model
        img: PIL Image
        
    Returns:
        Normalized embedding tensor (1, D)
    """
    inp = clip_processor(images=img, return_tensors="pt").to(clip_model.device)
    e = clip_model.get_image_features(**inp)
    return e / e.norm(dim=-1, keepdim=True)


@torch.no_grad()
def stella_text_embedding(sentence_model, text: str) -> torch.Tensor:
    """Compute STELLA text embedding for a single text string.
    
    Args:
        sentence_model: STELLA sentence transformer model
        text: Input text
        
    Returns:
        Normalized embedding tensor (1, D)
    """
    return sentence_model.encode([text], convert_to_tensor=True, normalize_embeddings=True)


@torch.no_grad()
def stella_text_embeddings_batch(sentence_model, texts: List[str], batch_size: int = 64) -> torch.Tensor:
    """Compute STELLA text embeddings for a batch of texts.
    
    Args:
        sentence_model: STELLA sentence transformer model
        texts: List of texts
        batch_size: Batch size for processing
        
    Returns:
        Normalized embedding tensor (N, D)
    """
    return sentence_model.encode(texts, batch_size=batch_size, convert_to_tensor=True, normalize_embeddings=True)


def fuse_fclip(text_embed: torch.Tensor, ref_img_embed: torch.Tensor, w_cap: float = 0.7, w_ref: float = 0.3) -> torch.Tensor:
    """Fuse CLIP text and reference image embeddings with weighted average.
    
    Args:
        text_embed: Text embedding tensor
        ref_img_embed: Reference image embedding tensor
        w_cap: Weight for text embedding
        w_ref: Weight for reference image embedding
        
    Returns:
        Fused and normalized embedding
    """
    fused = w_cap * text_embed + w_ref * ref_img_embed
    return fused / (fused.norm(dim=-1, keepdim=True) + 1e-12)


@torch.no_grad()
def rank_by_embed(image_embeds: torch.Tensor, query_embed: torch.Tensor):
    """Rank images by similarity to query embedding.
    
    Args:
        image_embeds: Image embeddings (N, D)
        query_embed: Query embedding (1, D) or (D,)
        
    Returns:
        Tuple of (order, scores) where order is list of indices sorted by similarity descending
    """
    sims = (query_embed @ image_embeds.T).squeeze(0)  # (N,)
    order = torch.argsort(sims, descending=True).tolist()
    scores = sims[order].tolist()
    return order, scores
