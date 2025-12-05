"""Evaluation script for RefVidSum - Run on full dataset."""

import os
import sys
import json
import argparse
from tqdm import tqdm

# Add parent directory to path to allow imports from src/
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
sys.path.insert(0, project_root)

from src.pipeline import load_config, summarize_video
from src.models.image_generator import ImageGenerator
from src.models.caption_model import CaptionModel
from src.models.clip_model import FashionCLIPModel
from src.models.text_encoder import STELLAEncoder
from src.query_refinement import QueryRefiner
from src.utils import load_jsonl_all, parse_vid_token
from src.evaluation import compute_precision_recall_f1_iou, print_evaluation_results


def main():
    parser = argparse.ArgumentParser(description="Run RefVidSum evaluation")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config file")
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Initialize models
    print("Loading models...")
    device = config['device']
    cache_dir = config.get('cache_dir')
    
    query_refiner = QueryRefiner(model_name=config['models']['gemini_model'])
    image_gen = ImageGenerator(config['models']['stable_diffusion'], device=device, cache_dir=cache_dir)
    caption_model = CaptionModel(config['models']['blip'], device=device, cache_dir=cache_dir)
    clip_model = FashionCLIPModel(config['models']['fashion_clip'], device=device, cache_dir=cache_dir)
    stella_model = STELLAEncoder(config['models']['stella'], device=device, cache_dir=cache_dir)
    
    print("Models loaded successfully!")
    
    # Load data
    jsonl_path = config['paths']['jsonl_path']
    videos_dir = config['paths']['videos_dir']
    output_dir = config['paths']['output_dir']
    
    items = load_jsonl_all(jsonl_path)
    print(f"Loaded {len(items)} items from {jsonl_path}")
    
    # Process each item
    all_results = []
    
    for idx, item in enumerate(tqdm(items, desc="Processing videos")):
        vid_token = item["vid"]
        query = item["query"]
        
        # Parse video token
        yid, start_sec, end_sec = parse_vid_token(vid_token)
        video_path = os.path.join(videos_dir, f"{yid}.mp4")
        
        if not os.path.exists(video_path):
            print(f"Skipping {vid_token}: video not found at {video_path}")
            continue
        
        print(f"\nPicked item:")
        print(f" - vid: {vid_token}")
        print(f" - query: {query}")
        print(f"Resolved video: {video_path}")
        print(f"Time range: {start_sec} -> {end_sec}")
        
        try:
            # Run summarization
            result = summarize_video(
                video_path=video_path,
                start_sec=start_sec,
                end_sec=end_sec,
                item=item,
                config=config,
                query_refiner=query_refiner,
                image_gen=image_gen,
                caption_model=caption_model,
                clip_model=clip_model,
                stella_model=stella_model,
                output_dir=output_dir
            )
            
            # Compute metrics
            gt_ids = result['gt_frame_ids']
            pred_ids = set(result['selected_indices'])
            metrics = compute_precision_recall_f1_iou(gt_ids, pred_ids)
            print_evaluation_results(metrics)
            
            # Store results
            all_results.append({
                "vid": vid_token,
                "query": query,
                "metrics": metrics,
                "refined_query": result['refined_video_query'],
                "num_frames": result['extracted_frames_count'],
                "num_selected": len(pred_ids)
            })
            
        except Exception as e:
            print(f"Error processing {vid_token}: {e}")
            continue
    
    # Save results
    results_path = os.path.join(output_dir, "results.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n\nSaved results to {results_path}")
    
    # Compute average metrics
    if all_results:
        avg_precision = sum(r['metrics']['precision'] for r in all_results) / len(all_results)
        avg_recall = sum(r['metrics']['recall'] for r in all_results) / len(all_results)
        avg_f1 = sum(r['metrics']['f1score'] for r in all_results) / len(all_results)
        avg_iou = sum(r['metrics']['iou'] for r in all_results) / len(all_results)
        
        print("\n=== Average Results ===")
        print(f"Precision: {avg_precision:.3f}")
        print(f"Recall   : {avg_recall:.3f}")
        print(f"F1       : {avg_f1:.3f}")
        print(f"IoU      : {avg_iou:.3f}")


if __name__ == "__main__":
    main()
