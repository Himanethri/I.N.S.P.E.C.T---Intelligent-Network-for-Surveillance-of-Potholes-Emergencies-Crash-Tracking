import cv2
import numpy as np
import logging

logger = logging.getLogger(__name__)


def align_frame(frame: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """
    Align *frame* to *reference* using ECC (Enhanced Correlation Coefficient).

    Returns the aligned frame. Falls back to the original frame if ECC fails.
    """
    try:
        # Work in grayscale for ECC
        gray_ref   = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
        gray_frame = cv2.cvtColor(frame,     cv2.COLOR_BGR2GRAY)

        # Use an Euclidean (translation + rotation) warp model
        warp_mode   = cv2.MOTION_EUCLIDEAN
        warp_matrix = np.eye(2, 3, dtype=np.float32)

        criteria = (
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
            50,       # max iterations
            1e-4,     # epsilon
        )

        _, warp_matrix = cv2.findTransformECC(
            gray_ref, gray_frame, warp_matrix, warp_mode, criteria
        )

        h, w = reference.shape[:2]
        aligned = cv2.warpAffine(
            frame, warp_matrix, (w, h),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        )
        return aligned

    except cv2.error as exc:
        logger.warning("ECC alignment failed (%s). Using original frame.", exc)
        return frame


def apply_clahe(frame: np.ndarray,
                clip_limit: float = 2.0,
                tile_size: tuple  = (8, 8)) -> np.ndarray:
    """
    Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) to improve
    visibility in shadows, glare, and poor lighting conditions.
    """
    lab   = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe   = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
    l_clahe = clahe.apply(l)

    lab_clahe = cv2.merge([l_clahe, a, b])
    return cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)


def reduce_noise(frame: np.ndarray,
                 kernel_size: int = 5) -> np.ndarray:
    """
    Apply Gaussian blur to reduce sensor / compression noise.
    *kernel_size* must be an odd, positive integer.
    """
    if kernel_size % 2 == 0:
        kernel_size += 1
    return cv2.GaussianBlur(frame, (kernel_size, kernel_size), 0)


def preprocess(frame: np.ndarray,
               reference: np.ndarray | None = None) -> np.ndarray:
    """
    Run the full preprocessing pipeline on *frame*.

    Args:
        frame:     The current raw frame (BGR).
        reference: The first frame of the video, used as ECC anchor.
                   If None, ECC alignment is skipped.

    Returns:
        Enhanced frame ready for YOLOv8 inference.
    """
    if reference is not None:
        frame = align_frame(frame, reference)

    frame = apply_clahe(frame)
    frame = reduce_noise(frame)
    return frame
