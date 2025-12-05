"""Video processing utilities for frame extraction and manipulation."""

import os
import cv2
import numpy as np
from PIL import Image
from typing import List, Tuple, Dict, Any, Optional


def get_video_fps(path: str, fallback: int = 30) -> int:
    """Get video FPS safely with fallback if not found.
    
    Args:
        path: Path to video file
        fallback: Fallback FPS if detection fails
        
    Returns:
        FPS as integer
    """
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    cap.release()
    try:
        fps = int(round(fps))
        return fps if fps > 0 else fallback
    except:
        return fallback


def get_video_props(path: str, fallback_fps: int = 30):
    """Get FPS and video resolution.
    
    Args:
        path: Path to video file
        fallback_fps: Fallback FPS if detection fails
        
    Returns:
        Tuple of (fps, (width, height))
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    fps = int(round(fps)) if fps > 0 else fallback_fps
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    return fps, (w, h)


def extract_all_frames_range_local(
    video_path: str,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
    return_indices: bool = True
):
    """Extract frames from the given time range, with LOCAL IDs starting from 0.
    
    Args:
        video_path: Path to video file
        start_sec: Start time in seconds (None = from beginning)
        end_sec: End time in seconds (None = to end)
        return_indices: Whether to return frame metadata
        
    Returns:
        If return_indices is True:  (frames, metas)
        If return_indices is False: frames
        
        frames: List of PIL.Image objects
        metas: List of dict with keys: fid, t_abs_sec, t_rel_sec, uid
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    
    start_local = float(start_sec or 0.0)
    end_local = float(end_sec) if end_sec is not None else (total / max(fps, 1e-9))
    
    start_f = int(round(start_local * fps))
    end_f = int(round(end_local * fps))
    start_f = max(0, min(start_f, max(0, total - 1)))
    end_f = max(start_f + 1, min(end_f, total)) if total > 0 else end_f
    
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    
    frames, metas = [], []
    local_fid = 0
    
    while cap.isOpened() and (start_f + local_fid) < end_f:
        ok, frame = cap.read()
        if not ok:
            break
        
        pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        frames.append(pil_img)
        
        if return_indices:
            t_abs = (start_f + local_fid) / fps  # absolute time in original video
            t_rel = local_fid / fps              # relative time in clipped video
            metas.append({
                "fid": local_fid,                # Local ID starting from 0
                "t_abs_sec": float(t_abs),
                "t_rel_sec": float(t_rel),
                "uid": f"{os.path.basename(video_path)}#f{local_fid}",
            })
        
        local_fid += 1
    
    cap.release()
    return (frames, metas) if return_indices else frames


def get_windows_from_item(item: dict, duration: float) -> list:
    """Clean/clip relevant_windows (seconds) from an item to fit inside duration.
    
    Args:
        item: Data item with 'relevant_windows' key
        duration: Video clip duration in seconds
        
    Returns:
        List of cleaned [start, end] windows in seconds
    """
    wins = item.get("relevant_windows", []) or []
    clean = []
    for w in wins:
        if not (isinstance(w, (list, tuple)) and len(w) == 2):
            continue
        a, b = float(w[0]), float(w[1])
        if b <= a:
            continue
        a = max(0.0, a)
        b = min(float(duration), b)
        if b > a:
            clean.append([a, b])
    return clean


def windows_to_local_ids(windows: list, fps: int, total_frames: int) -> set:
    """Convert ground truth windows (in seconds) into local frame IDs [0 .. total_frames-1].
    
    Args:
        windows: List of [start_sec, end_sec] windows
        fps: Frames per second
        total_frames: Total number of frames in video
        
    Returns:
        Set of frame IDs that are in the windows
    """
    ids = set()
    for a, b in windows:
        fa = int(round(a * fps))
        fb = int(round(b * fps))
        if fb < fa:
            fa, fb = fb, fa
        fa = max(0, min(fa, total_frames - 1))
        fb = max(0, min(fb, total_frames - 1))
        for f in range(fa, fb + 1):
            ids.add(f)
    return ids


def save_frames_as_video(frames, out_path: str, fps: int):
    """Save a list of PIL frames as a single MP4 at given FPS.
    
    Args:
        frames: List of PIL.Image objects
        out_path: Output video path
        fps: Frames per second
    """
    if not frames:
        print(f"No frames to save: {out_path}")
        return
    first = np.array(frames[0])
    if first.ndim == 2:  # grayscale → BGR
        first = cv2.cvtColor(first, cv2.COLOR_GRAY2BGR)
    elif first.shape[2] == 4:  # RGBA → RGB
        first = cv2.cvtColor(first, cv2.COLOR_RGBA2RGB)
    h, w = first.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
    for f in frames:
        arr = np.array(f)
        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        elif arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2RGB)
        writer.write(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
    writer.release()
    print("Saved:", out_path)


def save_selected_frames(frames, sel_indices, out_dir="frames_selected", prefix="summary"):
    """Save selected frame images to disk (PNG) for quick inspection.
    
    Args:
        frames: List of PIL.Image objects
        sel_indices: List of indices to save
        out_dir: Output directory
        prefix: Filename prefix
        
    Returns:
        List of saved file paths
    """
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for r, i in enumerate(sel_indices, 1):
        p = os.path.join(out_dir, f"{prefix}_{r:02d}_idx_{i}.png")
        frames[i].save(p)
        paths.append(p)
    return paths


def export_range_video(video_path: str, out_path: str, start_sec: float, end_sec: float):
    """Export a single time-range [start_sec, end_sec] from the source video.
    
    Args:
        video_path: Source video path
        out_path: Output video path
        start_sec: Start time in seconds
        end_sec: End time in seconds
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fps, (W, H) = get_video_props(video_path)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (W, H))
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        writer.release()
        raise RuntimeError(f"Cannot open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    vid_fps = cap.get(cv2.CAP_PROP_FPS) or fps
    start_f = max(0, min(int(round(start_sec * vid_fps)), max(0, total - 1)))
    end_f = max(start_f + 1, min(int(round(end_sec * vid_fps)), total))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    fidx = start_f
    while cap.isOpened() and fidx < end_f:
        ok, frame = cap.read()
        if not ok:
            break
        if (frame.shape[1], frame.shape[0]) != (W, H):
            frame = cv2.resize(frame, (W, H))
        writer.write(frame)
        fidx += 1
    cap.release()
    writer.release()
    print("Saved:", out_path)


def export_windows_video(video_path: str, out_path: str, windows_abs: List[Tuple[float, float]]):
    """Export multiple windows (absolute seconds) merged into one video.
    
    Args:
        video_path: Source video path
        out_path: Output video path
        windows_abs: List of (start_sec, end_sec) tuples in absolute time
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fps, (W, H) = get_video_props(video_path)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (W, H))
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        writer.release()
        raise RuntimeError(f"Cannot open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    vid_fps = cap.get(cv2.CAP_PROP_FPS) or fps
    
    for a, b in sorted(windows_abs, key=lambda xy: xy[0]):
        start_f = max(0, min(int(round(a * vid_fps)), max(0, total - 1)))
        end_f = max(start_f + 1, min(int(round(b * vid_fps)), total))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
        fidx = start_f
        while cap.isOpened() and fidx < end_f:
            ok, frame = cap.read()
            if not ok:
                break
            if (frame.shape[1], frame.shape[0]) != (W, H):
                frame = cv2.resize(frame, (W, H))
            writer.write(frame)
            fidx += 1
    cap.release()
    writer.release()
    print("Saved:", out_path)
