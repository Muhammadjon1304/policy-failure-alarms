"""The ONE image resize used everywhere (demo regeneration, memory, rollout logs, DP inputs),
so demos, memory, policy and logged frames see identical pixels."""
import numpy as np


def area_resize(img: np.ndarray, size: int) -> np.ndarray:
    """HxWx3 uint8 -> size x size with INTER_AREA. size 0 or same size = returned unchanged."""
    if not size or img.shape[0] == size:
        return img
    import cv2

    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
