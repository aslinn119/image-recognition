"""Retry only weak queries without changing gallery descriptors or the original file."""
import cv2
import numpy as np

from .retrieval import _search_with_features
from .verification import verify_and_rerank


def enhance_gray(gray):
    high = float(np.percentile(gray, 98))
    if 0 < high < 120:
        return cv2.convertScaleAbs(gray, alpha=min(4.0, 235 / high))
    smooth = cv2.GaussianBlur(gray, (0, 0), 3.0)
    return cv2.addWeighted(gray, 3.0, smooth, -2.0, 0)


def retry_weak(path, index, model, config, result, features):
    settings = config["verification"]
    minimum = settings.get("notice_min_inliers", 12)
    if (not settings["enabled"] or not settings.get("retry_weak")
            or result.query_status not in {"ok", "no_features"}
            or any(c.verified and c.inliers >= minimum for c in result.candidates)
            or any(c.verification_status not in {"verified", "insufficient_matches",
                    "insufficient_inliers", "model_failed"} for c in result.candidates)):
        return result, features, "skipped"
    initial, enhanced = _search_with_features(path, index, model, config, gray_transform=enhance_gray)
    if initial.candidates:
        ranked = verify_and_rerank(enhanced, initial, index, config)
        first = ranked.candidates[0]
        if first.verified and first.inliers >= minimum:
            return ranked, enhanced, "adopted"
    return result, features, "retained"
