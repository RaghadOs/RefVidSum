"""Utility functions for RefVidSum."""

import json
import os
from typing import List, Dict, Any


def load_jsonl_all(path: str) -> List[Dict[str, Any]]:
    """Load all items from a JSONL file.
    
    Args:
        path: Path to the JSONL file
        
    Returns:
        List of dictionaries from the JSONL file
        
    Raises:
        RuntimeError: If the JSONL file is empty
    """
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    if not items:
        raise RuntimeError("JSONL is empty.")
    return items


def parse_vid_token(token: str):
    """Parse video token to extract YouTube ID and time range.
    
    Args:
        token: Video token in format "yid_start_end"
        
    Returns:
        Tuple of (yid, start_sec, end_sec)
    """
    parts = token.split("_")
    if len(parts) >= 3:
        try:
            start = float(parts[-2])
            end = float(parts[-1])
            yid = "_".join(parts[:-2])
            return yid, start, end
        except ValueError:
            return token, None, None
    else:
        return token, None, None


def ensure_dir(path: str):
    """Ensure directory exists, create if it doesn't."""
    os.makedirs(path, exist_ok=True)
