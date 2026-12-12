"""启动正式图库演示：python -m streamlit run scripts/adaptive_app.py"""
import sys
from pathlib import Path

import cv2
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from image_retrieval.app import run_app
from image_retrieval.config import load_config


@st.cache_resource
def configure_opencv():
    cv2.setNumThreads(min(8, cv2.getNumberOfCPUs()))
    return cv2.getNumThreads()


configure_opencv()
config = load_config()
config["retrieval"]["candidate_count"] = 25
config["verification"].update(
    first_pass=20, workers=4, mutual_nearest=True, reuse_gallery_features=True,
    formal_gallery_cache=True, notice_min_inliers=12, retry_weak=True,
)
run_app(config)
