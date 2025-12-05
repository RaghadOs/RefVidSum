# Reference Image Guided Frame Selection for Query-Based Video Summarization

**Raghad Alosaimi, Rawabi Almasoudi, Nora Alshareef, Haneyah Alunazi,  and Saleh Albelwi.**

## Overview

RefVidSum is a query-focused video summarization system that generates summaries guided by text queries and generated reference images. The system combines multiple state-of-the-art models:
- **Stable Diffusion** for reference image generation
- **BLIP** for frame captioning
- **Fashion-CLIP** for joint image-text embeddings
- **STELLA** for semantic text matching
- **Gemini** for query refinement

## Requirements

- Python 3.10+
- PyTorch 2.5.1
- CUDA-capable GPU

## Installation

1. **Clone repository:**
```bash
git clone https://github.com/RaghadOs/RefVidSum.git
cd reference-guided-video-summary
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Set Gemini API key:**
```bash
export GEMINI_API_KEY="your-api-key-here"
```

## Data Preparation

Organize your data in the following structure:
```
data/
├── videos/
├── annotations/
└── outputs/
```

The JSONL annotation file should have entries with:
- `vid`: Video token in format `{video_id}_{start_sec}_{end_sec}`
- `query`: Text query for summarization
- `relevant_windows`: Ground truth time windows (list of `[start, end]` pairs)

## Configuration

Edit `configs/config.yaml` to adjust parameters. Key settings:

### Model Settings
- `device`: `cuda` or `cpu`
- `cache_dir`: HuggingFace cache directory (`null` = use default `~/.cache/huggingface`)
- Model paths for Stable Diffusion, BLIP, Fashion-CLIP, STELLA, Gemini

### Video Processing
- `step_for_sampling`: Frame sampling step (1 = every frame)

### Reference Image Generation
- `num_images`: Number of images to generate (default: 6)
- `steps`: Diffusion inference steps (default: 28)
- `guidance`: Guidance scale (default: 7.0)
- `seed`: Random seed for reproducibility (default: 123)
- `height`, `width`: Image dimensions (default: 512x512)
- `negative_prompt`: Negative prompt for generation

### Frame Selection
- `target_k`: Frame selection threshold (default: 0.40)
- `threshold_ref`: Reference image similarity threshold, 0-1 (default: 0.30)
- `threshold_cap`: Caption similarity threshold, 0-1 (default: 0.30)

### Embeddings
- `caption_batch_size`: Batch size for BLIP captioning (default: 8)
- `caption_max_tokens`: Max tokens for captions (default: 30)
- `clip_batch_size`: Batch size for CLIP embeddings (default: 16)
- `stella_batch_size`: Batch size for STELLA embeddings (default: 64)
- `fusion_w_cap`: Weight for text in CLIP fusion, 0-1 (default: 0.7)
- `fusion_w_ref`: Weight for reference image in CLIP fusion, 0-1 (default: 0.3)

**Parameter Interpretations:**
- `target_k`: Frame selection threshold — higher values make selection more strict.
- `threshold_ref`/`threshold_cap`: Higher thresholds = more selective frame categorization
- `fusion_w_cap`/`fusion_w_ref`: Balance between query text and visual reference (sum should be 1.0)
- `cache_dir`: Set to a specific path if you want to control where models are downloaded

## Usage

### Run Evaluation

Process all videos in your dataset:

```bash
python scripts/evaluate.py --config configs/config.yaml
```

This will:
1. Load all models (Stable Diffusion, BLIP, CLIP, STELLA, Gemini)
2. Process each query-video pair from the JSONL file
3. Generate reference images using Stable Diffusion
4. Extract and rank video frames
5. Compute evaluation metrics (Precision, Recall, F1, IoU)
6. Save results to `data/outputs/results.json`

### Output Files

Results are saved in `data/outputs/`:
- `summary_full.mp4`: Video of selected frames
- `categorized_videos/`: Frame categories based on similarity thresholds
  - `summary_list_0_0.mp4`: Low ref, low caption similarity
  - `summary_list_1_0.mp4`: High ref, low caption similarity
  - `summary_list_0_1.mp4`: Low ref, high caption similarity
  - `summary_list_1_1.mp4`: High ref, high caption similarity
- `ref_images/`: Generated reference images with CLIP scores
- `results.json`: Evaluation metrics for all videos

## Project Structure

```
reference-guided-video-summary/
├── configs/
│   └── config.yaml           # All hyperparameters
├── src/
│   ├── models/               # Model wrappers
│   │   ├── image_generator.py   # Stable Diffusion
│   │   ├── caption_model.py     # BLIP
│   │   ├── clip_model.py        # Fashion-CLIP
│   │   └── text_encoder.py      # STELLA
│   ├── video_processing.py   # Frame extraction
│   ├── query_refinement.py   # Gemini refinement
│   ├── embeddings.py         # Embedding utilities
│   ├── frame_selection.py    # Selection logic
│   ├── evaluation.py         # Metrics computation
│   ├── pipeline.py           # Main pipeline
│   └── utils.py              # Helper functions
├── scripts/
│   └── evaluate.py           # Evaluation script
├── data/                     # Data directory (gitignored)
├── requirements.txt          # Python dependencies
├── .gitignore
└── README.md
```
