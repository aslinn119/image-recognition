"""图像检索界面。"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from image_retrieval.build_index import build_index, load_index, save_index
from image_retrieval.config import load_config, resolve_project_path
from image_retrieval.contracts import FeatureSet
from image_retrieval.retrieval import (
    _check_model,
    _search_with_features,
    build_retrieval_model,
    load_retrieval_model,
    save_retrieval_model,
)
from image_retrieval.features import load_features
from image_retrieval.robust import retry_weak
from image_retrieval.verification import draw_match_visualization, verify_and_rerank

PREVIEW_MAX_HEIGHT = 220


def _open_gallery(cache: Path, cfg: dict[str, Any], rebuild: bool):
    index_dir = cache / "index"
    model_dir = cache / "retrieval"
    if rebuild:
        index = build_index(resolve_project_path(cfg["paths"]["gallery"]), cfg)
        save_index(index, index_dir)
    else:
        index = load_index(index_dir)

    if not rebuild and (model_dir / "retrieval.npz").is_file():
        try:
            model = load_retrieval_model(model_dir)
            _check_model(index, model)
            return index, model
        except (ValueError, KeyError, OSError):
            pass
    model = build_retrieval_model(index, cfg)
    save_retrieval_model(model, model_dir)
    return index, model


def _clear_result() -> None:
    st.session_state.pop("last_search", None)


def _load_gallery(cache: Path, cfg: dict[str, Any], rebuild: bool) -> None:
    _clear_result()
    st.session_state.pop("gallery", None)
    st.session_state.pop("index_ms", None)
    start = perf_counter()
    try:
        st.session_state["gallery"] = _open_gallery(cache, cfg, rebuild)
    except NotImplementedError:
        st.warning("图库建库或索引加载接口尚未接通")
    except (OSError, ValueError) as exc:
        st.error(f"无法准备图库索引：{exc}")
    else:
        st.session_state["index_ms"] = (perf_counter() - start) * 1000


def _run_search(cache: Path, cfg: dict[str, Any], gallery, query: bytes, suffix: str, verify: bool) -> bool:
    _clear_result()
    index, model = gallery
    cache.mkdir(parents=True, exist_ok=True)
    warning = ""
    feat = None
    with TemporaryDirectory(dir=cache) as folder:
        path = Path(folder) / ("query" + suffix)
        path.write_bytes(query)
        started = perf_counter()
        action = "skipped"
        try:
            res, feat = _search_with_features(path, index, model, cfg)
        except NotImplementedError:
            st.warning("查询词频编码接口尚未接通")
            return False
        if verify and res.candidates:
            initial_times = res.timings_ms.copy()
            start = perf_counter()
            try:
                ranked = verify_and_rerank(feat, res, index, cfg)
            except NotImplementedError:
                warning = "几何验证接口尚未接通，当前显示初排结果"
            else:
                times = {**ranked.timings_ms, **initial_times}
                ms = (perf_counter() - start) * 1000
                times["verification_ms"] = ms
                times["total_ms"] = initial_times["total_ms"] + ms
                ranked.timings_ms = times
                res = ranked
        if verify and not warning:
            res, feat, action = retry_weak(path, index, model, cfg, res, feat)
            if action != "skipped":
                res.timings_ms["total_ms"] = (perf_counter() - started) * 1000

    # 只存字节与特征结果，临时文件随当次查询释放。
    st.session_state["last_search"] = {
        "result": res,
        "feat": feat,
        "elapsed_ms": res.timings_ms.get("total_ms"),
        "query": query,
        "warning": warning,
        "retry": action,
    }
    return True


def _draw_keypoints(query: bytes, feat: FeatureSet) -> np.ndarray | None:
    buf = np.frombuffer(query, dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    # 关键点坐标属于 processed_size，绘制前先将预览图缩放到同一尺寸。
    w, h = feat.processed_size
    if (bgr.shape[1], bgr.shape[0]) != (w, h):
        bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
    kps = [cv2.KeyPoint(float(x), float(y), 6) for x, y in feat.keypoints]
    vis = cv2.drawKeypoints(bgr, kps, None, color=(0, 220, 110))
    return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)


def _show_query_preview(query: bytes, feat: FeatureSet | None, show_kps: bool) -> None:
    preview = None
    cap = None
    if show_kps and feat is not None and feat.status == "ok":
        vis = _draw_keypoints(query, feat)
        if vis is not None:
            preview = Image.fromarray(vis)
            cap = f"SIFT 关键点 {len(feat.keypoints)} 个（{feat.processed_size[0]}x{feat.processed_size[1]}）"
    if preview is None:
        try:
            with Image.open(BytesIO(query)) as raw:
                preview = ImageOps.exif_transpose(raw).copy()
        except OSError:
            st.warning("查询图片无法读取")
            return

    if preview.height > PREVIEW_MAX_HEIGHT:
        w = max(1, round(preview.width * PREVIEW_MAX_HEIGHT / preview.height))
        preview = preview.resize((w, PREVIEW_MAX_HEIGHT), Image.Resampling.LANCZOS)
    st.image(preview, width="content")
    if cap:
        st.caption(cap)


def _show_metrics(gallery, saved: dict[str, Any] | None) -> None:
    times = saved["result"].timings_ms if saved is not None else {}
    n_gallery = f"{len(gallery[0].entries)} 张" if gallery is not None else "-"
    feat_str = f"{times['feature_ms']:.1f} ms" if "feature_ms" in times else "-"
    if "encode_ms" in times and "rank_ms" in times:
        bow_str = f"{times['encode_ms'] + times['rank_ms']:.1f} ms"
    else:
        bow_str = "-"
    total_str = f"{times['total_ms']:.1f} ms" if "total_ms" in times else "-"
    ver_delta = f"验证 {times['verification_ms']:.1f} ms" if "verification_ms" in times else None

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("图库规模", n_gallery, border=False)
    c2.metric("特征提取耗时", feat_str, border=False)
    c3.metric("词袋检索耗时", bow_str, border=False)
    c4.metric("验证与总耗时", total_str, delta=ver_delta, delta_color="off", delta_arrow="off", border=False)


def _rank_shift_text(initial_rank: int, final_rank: int) -> str:
    diff = initial_rank - final_rank
    if diff > 0:
        return f"较初排 ↑{diff}"
    if diff < 0:
        return f"较初排 ↓{-diff}"
    return "名次不变"


def _status_text(item) -> str:
    if item.verification_status == "not_run":
        return "未运行"
    if item.verified:
        return "通过验证"
    return f"未通过（{item.verification_status}）"


def _show_cards(items) -> None:
    for i in range(0, len(items), 3):
        for col, item in zip(st.columns(3), items[i:i + 3]):
            path = resolve_project_path(item.relative_path)
            with col.container(border=True):
                try:
                    with Image.open(path) as img:
                        st.image(img, width="stretch")
                except OSError:
                    st.warning("结果图片无法读取")
                rank = item.final_rank or item.initial_rank
                st.markdown(f"**第 {rank} 名**　相似度 {item.initial_score:.3f}")
                id_label = item.relative_path if item.image_id == item.relative_path else f"{item.image_id} · {item.relative_path}"
                st.caption(id_label)
                if item.verification_status != "not_run":
                    status = "通过验证" if item.verified else "未通过验证"
                    shift = _rank_shift_text(item.initial_rank, rank)
                    st.caption(f"{status} · 内点 {item.inliers} ({item.inlier_ratio:.1%}) · {shift}")


def _show_compare_table(items) -> None:
    rows = []
    for item in items:
        rank = item.final_rank or item.initial_rank
        rows.append({
            "图像 ID": item.image_id,
            "初排名次": item.initial_rank,
            "初排分数": round(item.initial_score, 4),
            "匹配数": item.matches,
            "内点数": item.inliers,
            "内点率": f"{item.inlier_ratio:.1%}",
            "验证状态": _status_text(item),
            "最终名次": rank,
        })
    st.dataframe(rows, width="stretch", hide_index=True)


def _match_notice(candidates, threshold):
    """提示只影响展示，不改动几何验证结果与评测排名。"""
    if not candidates or all(c.verification_status in {"not_run", "disabled"} for c in candidates):
        return None
    incomplete = any(c.verification_status not in {
        "verified", "insufficient_matches", "insufficient_inliers", "model_failed"
    } for c in candidates)
    best = max((c.inliers for c in candidates if c.verified), default=0)
    if incomplete:
        return "部分候选未能完成验证，请检查特征缓存与配置。"
    if not best:
        return "当前候选中未找到可靠匹配。请尝试换个角度或改善光照。"
    if best < threshold:
        return f"匹配证据较弱，最多只有 {best} 对内点，低于提示阈值 {threshold}。请核对候选图。"
    return None


def _show_results(saved: dict[str, Any] | None, k: int, config: dict[str, Any]) -> None:
    items = saved["result"].candidates[:k] if saved is not None else []
    if saved is not None:
        if saved["warning"]:
            st.warning(saved["warning"])
        if saved.get("retry") == "adopted":
            st.caption("已采用增强后的查询特征，耗时包含两次检索。")
        elif saved.get("retry") == "retained":
            st.caption("增强后证据仍不足，保留原始排名。")
        if (config["verification"].get("first_pass") or config["verification"].get("deep_search")) and saved["result"].candidates:
            checked = sum(c.verification_status not in {"not_run", "disabled"} for c in saved["result"].candidates)
            if checked:
                st.caption(f"本次验证 {checked} 张候选图")
        summary = f"候选图 {len(items)} 张"
        if saved["elapsed_ms"] is not None:
            summary += f" · 查询耗时 {saved['elapsed_ms']:.1f} 毫秒"
        st.caption(summary)

    threshold = config["verification"].get("notice_min_inliers")
    notice = _match_notice(saved["result"].candidates, threshold) if saved and threshold else None
    if notice:
        st.warning(notice)
    tab1, tab2 = st.tabs(["候选图（仅供参考）" if notice else "Top-K 检索结果", "初排与重排对比"])
    with tab1:
        if saved is None:
            st.info("检索完成后，结果会显示在这里。")
        elif not items:
            st.info(saved["result"].message or "没有可显示的候选图片")
        else:
            if notice:
                with st.expander("查看候选图片"):
                    _show_cards(items)
            else:
                _show_cards(items)
    with tab2:
        if saved is None:
            st.info("检索完成后，初排与重排对比明细会显示在这里。")
        elif not items:
            st.info(saved["result"].message or "没有可对比的候选图片")
        else:
            _show_compare_table(items)
            available = {item.image_id: item for item in items if item.inliers > 0}
            if available:
                selected = st.selectbox("查看内点连线", list(available), index=None,
                                        placeholder="选择一张候选图")
                if selected is not None:
                    index, _ = st.session_state["gallery"]
                    try:
                        path = index.metadata["feature_cache"][selected]
                        features = load_features(resolve_project_path(path))
                        image = cv2.imdecode(np.frombuffer(saved["query"], np.uint8), cv2.IMREAD_COLOR)
                        canvas = draw_match_visualization(saved["feat"], features, config, image)
                        st.image(canvas, channels="BGR", width="stretch",
                                 caption=f"{_status_text(available[selected])} · 最多显示 60 对内点")
                    except (OSError, KeyError, ValueError, cv2.error):
                        st.warning("无法绘制连线，请检查图片和特征缓存。")


def run_app(config: dict[str, Any]) -> None:
    st.set_page_config(page_title="图像检索系统", layout="wide", initial_sidebar_state="expanded")
    st.markdown("<style>.block-container{padding-top:1.5rem;padding-bottom:1rem;}</style>", unsafe_allow_html=True)
    cache = resolve_project_path(config["paths"]["cache"])

    st.subheader("图像检索系统")
    st.caption("基于 SIFT 局部特征 · 视觉词袋 TF-IDF 初排 · RANSAC 几何验证重排")

    with st.sidebar:
        st.markdown("**索引管理**")
        load = st.button("加载索引", width="stretch")
        rebuild = st.button("重建索引", width="stretch")
        if load or rebuild:
            _load_gallery(cache, config, rebuild)
        gallery = st.session_state.get("gallery")
        if gallery is None:
            st.caption("图库索引未加载")
        else:
            msg = f"图库已加载 · {len(gallery[0].entries)} 张"
            if "index_ms" in st.session_state:
                msg += f" · 耗时 {st.session_state['index_ms']:.1f} ms"
            st.caption(msg)

        st.divider()
        st.markdown("**检索参数**")
        n = config["retrieval"]["candidate_count"]
        k = 1
        if n > 1:
            k = st.slider(
                "显示结果数量",
                1,
                n,
                min(n, max(1, config["retrieval"]["display_top_k"])),
                key="display_top_k",
                on_change=_clear_result if (config["verification"].get("first_pass") or st.session_state.get("deep_search")) else None,
            )
        if config["verification"].get("first_pass"):
            config = {**config, "retrieval": {**config["retrieval"], "display_top_k": k}}
            st.caption("先验证 20 张，通过数不足显示数量时扩至 25 张。调整数量后请重新检索。")
        verify = st.toggle(
            "几何验证",
            value=config["verification"]["enabled"],
            key="verify",
            on_change=_clear_result,
        )

        settings = config["verification"].copy()
        robust = st.checkbox("增强检索", key="robust", value=settings.get("retry_weak", False),
                             disabled=not verify, on_change=_clear_result,
                             help="并行验证并复用图库特征。证据不足时尝试提亮或锐化一次，可能增加耗时。")
        settings["retry_weak"] = verify and robust
        if settings["retry_weak"]:
            settings.update(workers=4, reuse_gallery_features=True, notice_min_inliers=12)
        else:
            # 演示入口预设了增强参数，取消勾选时恢复基础验证行为。
            settings.update(workers=1, reuse_gallery_features=False)
            settings.pop("notice_min_inliers", None)
        mutual = st.checkbox("双向匹配", key="mutual", value=settings.get("mutual_nearest", False),
                             disabled=not verify, on_change=_clear_result)
        settings.update(enabled=verify, mutual_nearest=mutual)
        if not settings.get("first_pass"):
            deep = st.checkbox("深度检索", key="deep_search", value=settings.get("deep_search", False),
                               disabled=not verify, on_change=_clear_result,
                               help="先验证 20 张，证据不足时分批补验，最多 400 张。只使用当前图库，耗时可能增加。")
            settings["deep_search"] = verify and deep
            if settings["deep_search"]:
                config = {**config, "retrieval": {**config["retrieval"],
                          "candidate_count": 400, "display_top_k": k}}
                st.caption("深度检索按显示数量判断是否补验，优先展示匹配点分散在不同图库特征上的结果。")
        config = {**config, "verification": settings}

    saved = st.session_state.get("last_search")
    left, right = st.columns([1, 2.2], gap="medium")

    with left.container(border=True):
        st.markdown("**查询图片**")
        img = st.file_uploader(
            "选择查询图片",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            key="query_upload",
            on_change=_clear_result,
        )
        query = None if img is None else (saved["query"] if saved is not None else img.getvalue())
        if st.button("开始检索", type="primary", width="stretch", disabled=gallery is None or query is None):
            if _run_search(cache, config, gallery, query, Path(img.name).suffix.lower(), verify):
                st.rerun()

        feat = saved.get("feat") if saved is not None else None
        can_show_kps = feat is not None and feat.status == "ok" and len(feat.keypoints) > 0
        show_kps = st.checkbox("显示查询图 SIFT 关键点", key="show_kps", disabled=not can_show_kps)
        if query is not None:
            _show_query_preview(query, feat, show_kps)

    with right.container(border=True):
        _show_metrics(gallery, saved)
        _show_results(saved, k, config)


if __name__ == "__main__":
    run_app(load_config())
