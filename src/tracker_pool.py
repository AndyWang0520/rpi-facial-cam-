"""
Simple tracker pool that prefers MOSSE and falls back to KCF if unavailable.
"""
import cv2

def create_tracker():
    # Try MOSSE (very fast, good for Pi)
    try:
        return cv2.legacy.TrackerMOSSE_create()
    except Exception:
        pass
    # Try KCF
    try:
        return cv2.legacy.TrackerKCF_create()
    except Exception:
        pass
    # Newer API names (OpenCV >= 4.10 sometimes moves things)
    try:
        return cv2.TrackerMOSSE_create()
    except Exception:
        pass
    try:
        return cv2.TrackerKCF_create()
    except Exception:
        pass
    raise RuntimeError("No suitable OpenCV tracker found (MOSSE/KCF). Make sure opencv-contrib is installed.")