"""Main pipeline for RefVidSum - Video summarization with reference images."""

import os
import yaml
from typing import Dict, Any

from src.models.image_generator import ImageGenerator
from src.models.caption_model import CaptionModel
from src.models.clip_model import FashionCLIPModel
from src.models.text_encoder import STELLAEncoder
from src.query_refinement import QueryRefiner
from src.video_processing import (
    extract_all_frames_range_local,
    get_video_fps,
    get_windows_from_item,
    windows_to_local_ids,
    save_frames_as_video,
    save_selected_frames
)
from src.embeddings import (
    fclip_image_embeddings,
    fclip_text_embedding,
    fclip_single_image_embedding,
    stella_text_embedding,
    stella_text_embeddings_batch,
    fuse_fclip,
    rank_by_embed
)
from src.frame_selection import categorize_frames


def load_config(config_path: str = "configs/config.yaml") -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def summarize_video(
    video_path: str,
    start_sec: float,
    end_sec: float,
    item: dict,
    config: dict,
    query_refiner,
    image_gen,
    caption_model,
    clip_model,
    stella_model,
    output_dir: str = "data/outputs"
) -> dict:
    """Summarize a video clip using query and reference images.
    
    Args:
        video_path: Path to video file
        start_sec: Start time in seconds
        end_sec: End time in seconds
        item: Data item with query and relevant_windows
        config: Configuration dict
        query_refiner: QueryRefiner instance
        image_gen: ImageGenerator instance
        caption_model: CaptionModel instance
        clip_model: FashionCLIPModel instance
        stella_model: STELLAEncoder instance
        output_dir: Output directory
        
    Returns:
        Dict with results including paths, metrics, etc.
    """
    # Setup output directories
    ref_img_dir = os.path.join(output_dir, "ref_images")
    summary_dir = os.path.join(output_dir, "summaries")
    categorized_dir = os.path.join(output_dir, "categorized_videos")
    
    os.makedirs(ref_img_dir, exist_ok=True)
    os.makedirs(summary_dir, exist_ok=True)
    os.makedirs(categorized_dir, exist_ok=True)
    
    # (1) Refined query
    raw_query = item.get("query", "")
    refined_video_query = query_refiner.refine_query_gemini(raw_query)
    image_prompt = query_refiner.refine_image_prompt_gemini(raw_query)
    
    # (2) Generate reference images
    base_name = os.path.basename(video_path).split('.')[0]
    best_img, best_path, all_paths, ref_scores = image_gen.generate_reference_images_best(
        clip_model.processor,
        clip_model.model,
        prompt_text=image_prompt,
        num_images=config['reference']['num_images'],
        steps=config['reference']['steps'],
        guidance=config['reference']['guidance'],
        seed=config['reference']['seed'],
        height=config['reference']['height'],
        width=config['reference']['width'],
        negative_prompt=config['reference']['negative_prompt'],
        out_dir=ref_img_dir,
        filename_prefix=base_name
    )
    
    # (3) Extract all frames
    frames, metas = extract_all_frames_range_local(
        video_path=video_path,
        start_sec=start_sec,
        end_sec=end_sec,
        return_indices=True
    )
    if not frames:
        raise RuntimeError("No frames extracted. Check video/time range.")
    
    # (4) Get GT frame IDs
    fps = get_video_fps(video_path, fallback=30)
    duration = float(end_sec - start_sec)
    wins = get_windows_from_item(item, duration)
    gt_local_ids = windows_to_local_ids(wins, fps, len(metas)) if wins else set()
    
    # (5) Embedding and ranking frames
    image_embeds = fclip_image_embeddings(clip_model.processor, clip_model.model, frames, batch_size=config['embeddings']['clip_batch_size'])
    text_embed = fclip_text_embedding(clip_model.processor, clip_model.model, refined_video_query)
    ref_img_embed = fclip_single_image_embedding(clip_model.processor, clip_model.model, best_img)
    fused_embed = fuse_fclip(text_embed, ref_img_embed, 
                             w_cap=config['embeddings']['fusion_w_cap'], 
                             w_ref=config['embeddings']['fusion_w_ref'])
    order_desc, fused_scores = rank_by_embed(image_embeds, fused_embed)
    
    # (6) Select frames (top-k)
    target_k = config['selection']['target_k']
    selected = order_desc[:target_k]
    print(f"Selected {len(selected)} frames")
    
    # (7) Captioning + STELLA similarities
    captions = caption_model.caption_frames(frames, 
                                           max_new_tokens=config['embeddings']['caption_max_tokens'],
                                           batch_size=config['embeddings']['caption_batch_size'])
    ref_sims = (ref_img_embed @ image_embeds.T).squeeze(0).tolist()
    q_vec = stella_text_embedding(stella_model.model, refined_video_query)
    cap_mat = stella_text_embeddings_batch(stella_model.model, captions, batch_size=config['embeddings']['stella_batch_size'])
    cap_sims = (q_vec @ cap_mat.T).squeeze(0).tolist()
    
    # (8) Frame categorization
    thr_ref = config['selection']['threshold_ref']
    thr_cap = config['selection']['threshold_cap']
    l00, l10, l01, l11 = categorize_frames(frames, ref_sims, cap_sims, thr_ref, thr_cap)
    
    # (9) Save results
    summary_frames = [frames[i] for i in selected]
    summary_video_path = os.path.join(summary_dir, "summary_full.mp4")
    save_frames_as_video(summary_frames, summary_video_path, fps)
    
    cat_paths = {
        "list_0_0": os.path.join(categorized_dir, "summary_list_0_0.mp4"),
        "list_1_0": os.path.join(categorized_dir, "summary_list_1_0.mp4"),
        "list_0_1": os.path.join(categorized_dir, "summary_list_0_1.mp4"),
        "list_1_1": os.path.join(categorized_dir, "summary_list_1_1.mp4"),
    }
    save_frames_as_video(l00, cat_paths["list_0_0"], fps)
    save_frames_as_video(l10, cat_paths["list_1_0"], fps)
    save_frames_as_video(l01, cat_paths["list_0_1"], fps)
    save_frames_as_video(l11, cat_paths["list_1_1"], fps)
    
    # (10) Return results
    return {
        "refined_video_query": refined_video_query,
        "image_prompt": image_prompt,
        "best_ref_image_path": best_path,
        "all_ref_image_paths": all_paths,
        "ref_scores": ref_scores,
        "extracted_frames_count": len(frames),
        "selected_indices": selected,
        "gt_frame_ids": gt_local_ids,
        "lists_counts": {
            "list_0_0": len(l00),
            "list_1_0": len(l10),
            "list_0_1": len(l01),
            "list_1_1": len(l11),
        },
        "summary_video_path": summary_video_path,
        "categorized_videos": cat_paths,
    }
