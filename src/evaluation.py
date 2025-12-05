"""Evaluation metrics for video summarization."""

from typing import Set


def compute_precision_recall_f1_iou(gt_ids: Set[int], pred_ids: Set[int]):
    """Compute evaluation metrics for frame-level prediction.
    
    Args:
        gt_ids: Ground truth frame IDs
        pred_ids: Predicted frame IDs
        
    Returns:
        Dict with keys: precision, recall, f1, iou, tp, fp, fn, tn, universe_size
    """
    # For partial evaluation (GT ∪ Summary)
    universe = gt_ids | pred_ids
    tp = len(gt_ids & pred_ids)
    fp = len(pred_ids - gt_ids)
    fn = len(gt_ids - pred_ids)
    tn = 0  # Not counted in this evaluation
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    
    return {
        "precision": precision,
        "recall": recall,
        "f1score": f1,
        "iou": iou,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "universe_size": len(universe)
    }


def print_evaluation_results(metrics: dict):
    """Print evaluation results in a formatted way.
    
    Args:
        metrics: Dict from compute_precision_recall_f1_iou()
    """
    print("=== Partial Evaluation (GT ∪ Summary) ===")
    print(f"Universe size : {metrics['universe_size']}")
    print(f"TP={metrics['tp']}, FP={metrics['fp']}, FN={metrics['fn']}, TN={metrics['tn']}")
    print(f"Precision: {metrics['precision']:.3f}")
    print(f"Recall   : {metrics['recall']:.3f}")
    print(f"F1       : {metrics['f1score']:.3f}")
    print(f"IoU      : {metrics['iou']:.3f}")
