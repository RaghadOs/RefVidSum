"""Frame selection and categorization based on similarity thresholds."""

import torch
from typing import List, Tuple


def categorize_frames(frames, ref_sims: List[float], cap_sims: List[float], thr_ref: float = 0.30, thr_cap: float = 0.30):
    """Categorize frames into 4 lists based on similarity thresholds.
    
    Args:
        frames: List of PIL images
        ref_sims: Reference image similarities
        cap_sims: Caption similarities
        thr_ref: Reference similarity threshold
        thr_cap: Caption similarity threshold
        
    Returns:
        Tuple of (l00, l10, l01, l11) where:
        - l00: ref < thr_ref AND cap < thr_cap
        - l10: ref >= thr_ref AND cap < thr_cap
        - l01: ref < thr_ref AND cap >= thr_cap
        - l11: ref >= thr_ref AND cap >= thr_cap
    """
    l00, l10, l01, l11 = [], [], [], []
    for f, sr, sc in zip(frames, ref_sims, cap_sims):
        if sr < thr_ref and sc < thr_cap:
            l00.append(f)
        elif sr >= thr_ref and sc < thr_cap:
            l10.append(f)
        elif sr < thr_ref and sc >= thr_cap:
            l01.append(f)
        else:
            l11.append(f)
    return l00, l10, l01, l11
