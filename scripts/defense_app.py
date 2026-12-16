"""Run with python -m streamlit run scripts/defense_app.py"""
import hashlib
import json
from pathlib import Path
import sys


import numpy as np
from PIL import Image, ImageOps
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from image_retrieval import app
from image_retrieval.config import load_config, resolve_project_path
from image_retrieval.build_index import load_index
from image_retrieval.contracts import GalleryEntry, GalleryIndex
from image_retrieval.retrieval import build_retrieval_model

R = ROOT / "results"
CACHE = ROOT / "cache"
SCALE = CACHE / "scale5000_results"
GEN = R / "generalization/k256_20261214_094338"
MAP = R / "map_inverted"
BLUE = "#074E9E"
TEAL = "#00857F"


def data(path):
    return pd.read_csv(path, encoding="utf-8-sig")


def record(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


@st.cache_resource(max_entries=3, show_spinner=False)
def gallery(size, words, joint, backend):
    base = load_index(CACHE / f"a_k{words}/index")
    if len(base.entries) != 120 or base.vocabulary.shape != (words, 128):
        raise ValueError("基础索引与实验设置不符，请重新构建对应词典。")
    cfg = load_config(ROOT / f"configs/experiments/k{words}.json")
    cfg["retrieval"]["backend"] = backend
    index = base
    if size > 120:
        if words != 256 or (joint and size != 5000):
            raise ValueError("该规模没有对应的词典与词频矩阵。")
        table = data(SCALE / "manifest.csv")
        entries = base.entries + [GalleryEntry(r.image_id, r.image_id, "ok", int(r.features))
                                  for r in table.iloc[:size-120].itertuples()]
        ids = [e.image_id for e in entries]
        if ids != data(R / "scale5000/gallery.csv").image_id.tolist()[:size]:
            raise ValueError("图库顺序与实验清单不一致。")
        mapping = dict(base.metadata["feature_cache"])
        mapping.update({i: i[:-4] + ".npz" for i in ids[120:]})
        if joint:
            folder = SCALE / "joint256"
            vocab = np.load(folder / "vocabulary5000.npy")
            counts = np.load(folder / "counts5000.npy")
            expected = record(folder / "training.json")["hash5000"]
        else:
            vocab = base.vocabulary
            counts = np.vstack([base.counts, np.load(SCALE / "counts.npy")[:size-120]])
            expected = record(SCALE / "build.json")["vocabulary_sha256"]
        if hashlib.sha256(vocab.tobytes()).hexdigest() != expected:
            raise ValueError("词典摘要与缓存不一致，请重新编码。")
        if counts.shape != (size, words) or not np.array_equal(
                counts.sum(axis=1), [e.num_features for e in entries]):
            raise ValueError("特征数量与图库条目不匹配。")
        files = {p.name for p in (CACHE / "scale_food500_v1").iterdir()}
        if any(Path(p).name not in files for i in ids[120:] for p in (i, mapping[i])):
            raise ValueError("扩展图库缺少图片或 SIFT 缓存。")
        index = GalleryIndex(vocab, counts, entries, dict(base.metadata, feature_cache=mapping))
    return index, build_retrieval_model(index, cfg)


def metrics(values):
    for col, (label, value) in zip(st.columns(len(values)), values):
        col.metric(label, value)


def panel(title, subtitle):
    st.subheader(title)
    st.caption(subtitle)


def plot(df, x, ys, pct=False):
    import altair as alt
    frame = df.melt(id_vars=x, value_vars=ys, var_name="方法", value_name="数值")
    fmt = ".2%" if pct else ".2f"
    chart = alt.Chart(frame).mark_line(point=True, strokeWidth=3).encode(
        x=alt.X(x + ":O", sort=df[x].tolist(), axis=alt.Axis(labelAngle=0)),
        y=alt.Y("数值:Q", title="比例" if pct else "毫秒",
                axis=alt.Axis(format=".0%" if pct else ".1f"),
                scale=alt.Scale(domain=[0, 1]) if pct else alt.Scale(zero=True)),
        color=alt.Color("方法:N", scale=alt.Scale(range=[BLUE, TEAL]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=[x, "方法", alt.Tooltip("数值:Q", format=fmt)]
    ).properties(height=250)
    st.altair_chart(chart, width="stretch")


@st.cache_data(max_entries=96, show_spinner=False)
def preview(path, stamp, height):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        return ImageOps.pad(image, (round(height*1.12), height), color="#F2F6FA")


def photo(col, item, label, height=310):
    path = resolve_project_path(item.relative_path)
    try:
        col.image(preview(str(path), path.stat().st_mtime_ns, height), width="stretch")
    except OSError:
        col.warning("原图不可用")
    col.caption(label)


def compare(saved):
    items = saved["result"].candidates
    if not items:
        return
    with st.expander("初排与重排 · 前五张图片", expanded=True):
        for title, order in [("词袋初排", sorted(items, key=lambda v: v.initial_rank)),
                             ("几何重排", items)]:
            st.markdown(f"**{title}**")
            for col, item in zip(st.columns(5), order[:5]):
                path = Path(item.relative_path)
                name = (path.parent.name + " / " + path.stem) if path.parts[0] == "data" else "干扰图"
                photo(col, item, name)


def live():
    large = (SCALE / "counts.npy").exists()
    with st.sidebar:
        st.subheader("检索设置")
        if st.button("复现海报误检案例", width="stretch"):
            st.session_state.update(size=120, vocab=(128, False), method="dense",
                verify=True, mode="前 20 张", mutual=False, retry=False, shown=5,
                source="实拍样例", label="遮挡海报 · 原始查询")
            st.session_state.auto = True
        size = st.selectbox("图库规模", [120, 500, 1000, 2000, 5000] if large else [120],
                            key="size", format_func=lambda x: f"{x:,} 张")
        if not large:
            st.caption("扩展图库待准备，查看 scripts/scale5000/README.md。")
        options = [(256, False)]
        if size == 120:
            options += [(128, False), (512, False)]
        if size == 5000 and (SCALE / "joint256/counts5000.npy").exists():
            options += [(256, True)]
        if st.session_state.get("vocab") not in options:
            st.session_state.vocab = options[0]
        words, joint = st.selectbox("视觉词典", options, key="vocab",
            format_func=lambda x: f"{x[0]} 词 · {5000 if x[1] else 120} 张训练")
        backend = st.radio("相似度计算", ["dense", "inverted"], key="method", horizontal=True,
            format_func=lambda x: "全库扫描" if x == "dense" else "倒排索引")
        st.session_state.setdefault("verify", True)
        st.session_state.setdefault("shown", 5)
        verify = st.toggle("几何验证", key="verify")
        mode = st.selectbox("验证范围", ["前 20 张", "按需补验至 25 张", "固定 25 张"], key="mode", disabled=not verify)
        adaptive = verify and mode.startswith("按需")
        mutual = st.checkbox("双向匹配", key="mutual", disabled=not verify)
        retry = st.checkbox("弱匹配时增强重试", key="retry", disabled=not verify)
        k = st.slider("展示数量", 1, 10, key="shown")
        if adaptive:
            st.caption(f"前 20 张中通过验证的不足 {k} 张时，再检查 5 张。")
        if st.button("重新加载索引", width="stretch"):
            gallery.clear()
            app._clear_result()
    cfg = load_config(ROOT / f"configs/experiments/k{words}.json")
    cfg["retrieval"].update(backend=backend, candidate_count=25 if verify and mode != "前 20 张" else 20,
                            display_top_k=k)
    cfg["verification"].update(enabled=verify, workers=4, mutual_nearest=verify and mutual,
                               reuse_gallery_features=True, formal_gallery_cache=True,
                               retry_weak=verify and retry)
    if adaptive:
        cfg["verification"]["first_pass"] = 20
    if verify:
        cfg["verification"]["notice_min_inliers"] = 12
    panel("以图搜图", "上传照片或选择实拍样例。原始海报误检案例请用 120 张图库、128 词和前 20 张验证。")
    try:
        with st.spinner("正在校验并加载图库…"):
            pair = gallery(size, words, joint, backend)
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"无法加载该配置。{exc}")
        st.code(f"python scripts/build_gallery_index.py --config configs/experiments/k{words}.json")
        if size > 120:
            st.info("还需运行 scripts/scale5000/build.py，联合训练另需 train_joint.py。")
        return
    st.session_state.gallery = pair
    samples = {"遮挡海报 · 原始查询": "data/queries/poster_04_q03.jpg",
               "包装盒 · 原始查询": "data/queries/package_03_q03.jpg"}
    gen = data(GEN / "annotations/queries.csv").set_index("query_id")
    for label, key in zip(["严重遮挡 · 海报", "弱光 · 书封", "模糊 · 书封"],
                          ["poster_03_occlusion", "book_01_lowlight", "book_04_blur"]):
        samples[label] = gen.loc[key, "relative_path"]
    samples.update({r.query_id: r.relative_path for r in data(ROOT / "data/annotations/queries.csv").itertuples()})
    samples.update(gen.relative_path.to_dict())
    left, right = st.columns([1, 2.25], gap="large")
    with left:
        source = st.radio("查询来源", ["实拍样例", "上传图片"], key="source", horizontal=True)
        query, suffix = None, ".jpg"
        if source == "实拍样例":
            label = st.selectbox("选择样例", list(samples), key="label")
            path = resolve_project_path(samples[label])
            if path.is_file():
                query = path.read_bytes()
            else:
                st.warning("该样例未下载，可改用上传图片。")
        else:
            file = st.file_uploader("选择查询图", type=["jpg", "jpeg", "png", "webp"])
            if file:
                query, suffix = file.getvalue(), Path(file.name).suffix.lower()
        key = (size, words, joint, backend, verify, mode, mutual, retry, k if adaptive else 0,
               hashlib.sha256(query or b"").hexdigest())
        if st.session_state.get("query_key") != key:
            app._clear_result()
            st.session_state.query_key = key
        click = st.button("开始检索", type="primary", width="stretch", disabled=not query)
        show = st.checkbox("标出 SIFT 关键点")
        auto = st.session_state.pop("auto", False)
        if query and (click or auto):
            with st.spinner("检索中…"):
                app._run_search(CACHE, cfg, pair, query, suffix, verify)
        saved = st.session_state.get("last_search")
        if query:
            app._show_query_preview(query, saved["feat"] if saved else None, show)
        if saved and saved["feat"] is not None:
            st.caption(f"当前查询提取了 {len(saved['feat'].keypoints)} 个关键点")
    with right:
        if saved:
            app._show_metrics(pair, saved)
            if verify:
                compare(saved)
            app._show_results(saved, k, cfg)
        else:
            metrics([("图库照片", f"{size:,}"), ("视觉词", words), ("首批候选", 20 if adaptive else cfg["retrieval"]["candidate_count"])])
            st.markdown("#### 图库预览")
            st.caption("以下为图库样例。点击左侧“开始检索”后查看实际排名与匹配连线。")
            for col, i, title in zip(st.columns(3), [0, 40, 80], ["书封", "包装", "海报"]):
                entry = pair[0].entries[i]
                photo(col, entry, title + "  /  " + entry.relative_path.split("/")[-2], 440)


def table(frame, percent=()):
    frame = frame.copy()
    for name in percent:
        frame[name] = frame[name].map(lambda x: f"{x:.2%}")
    st.dataframe(frame.round(3), hide_index=True, width="stretch")


def algorithms():
    panel("算法对比", "以下为已保存的批量评测。每轮 36 张正查询，每张有 10 张相关图片。")
    section = st.radio("选择实验", ["词典与重排", "直接匹配", "按需补验", "倒排索引", "联合训练"],
                       horizontal=True, label_visibility="collapsed")
    if section == "词典与重排":
        rows = []
        for k in [128, 256, 512]:
            scores = record(MAP / f"k{k}/summary.json")["modes"]
            build = record(R / f"A/k{k}/build_metadata.json")["timings_ms"]
            for mode, title in [("off", "初排"), ("on", "几何重排")]:
                m = scores[mode]
                rows.append([k, title, m["top1"], m["precision_at_5"], m["mAP"],
                             m["mean_online_ms"], build["total_build"]/1000])
        df = pd.DataFrame(rows, columns=["词典规模", "阶段", "首位命中率", "前五查准率", "mAP", "在线 ms", "建库 s"])
        plot(df.pivot(index="词典规模", columns="阶段", values="mAP").reset_index(), "词典规模", ["初排", "几何重排"], True)
        table(df, ["首位命中率", "前五查准率", "mAP"])
        st.caption("固定前 20 张验证。建库时间取 A 的离线记录，同一词典只需建库一次。在线时间取公共评测。")
    elif section == "直接匹配":
        df = data(MAP / "B/comparison_summary.csv")
        df["方法"] = df.method.map({"baseline_bf_sift": "直接 SIFT 匹配", "bow_tfidf": "128 词初排"})
        st.markdown("#### 特征提取与搜索耗时（毫秒）")
        elapsed = df.rename(columns={"avg_feature_ms":"特征提取", "avg_search_ms":"匹配或编码排序"})
        st.bar_chart(elapsed, x="方法", y=["特征提取", "匹配或编码排序"], color=[BLUE, TEAL], height=240)
        table(df[["方法","top1_accuracy","precision_at_5","mAP","avg_total_ms"]].rename(
            columns={"top1_accuracy":"首位命中率","precision_at_5":"前五查准率","avg_total_ms":"在线 ms"}),
            ["首位命中率","前五查准率","mAP"])
        st.caption("B 模块 mAP 复测。只在本表内比较在线时间，不含图库准备。")
    elif section == "按需补验":
        a = data(R / "C/adaptive/queries.csv")
        rows = []
        for first, title in [(25, "固定验证 25 张"), (20, "先验 20 张，按需补 5 张")]:
            d = a[a["first"] == first]
            rows.append([title, d.checked.sum()/d.run.nunique(), d.hits5.mean()/5, d.ms.mean()])
        table(pd.DataFrame(rows, columns=["策略","每轮候选数","前五查准率","在线 ms"]), ["前五查准率"])
        st.markdown("#### 哪些查询触发了补验？")
        hits = a[(a["first"] == 20) & (a.checked > 20)]
        table(hits[["run","query","checked","hits5","ms"]].rename(columns={"run":"轮次","query":"查询","checked":"验证数量","hits5":"前五命中","ms":"耗时 ms"}))
        st.caption("128 词，启用双向匹配和弱匹配重试。每轮候选数不重复计算增强重试。")
    elif section == "倒排索引":
        df = data(MAP / "inverted/summary.csv")
        view = df.pivot(index="size",columns="backend",values="score_sort_ms").reset_index().rename(
            columns={"size":"图库张数","dense":"全库扫描","inverted":"倒排索引"})
        plot(view, "图库张数", ["全库扫描","倒排索引"])
        inv = df[df.backend=="inverted"]
        view["完整排名一致率"] = inv.same_order.to_numpy()
        view["初排 mAP"] = inv.mAP.to_numpy()
        table(view, ["完整排名一致率","初排 mAP"])
        st.caption("只计打分与排序，单位为毫秒。5000 张时矩阵约 81% 非零，倒排表跳过的项较少。")
        with st.expander("查看数组字节数、单独打分时间和分数误差"):
            table(df)
    else:
        t = record(R / "joint256/training.json")
        metrics([("120 张训练", f"{t['train120_s']:.2f} s"), ("5000 张训练", f"{t['train5000_s']:.2f} s"),
                 ("联合训练描述子",f"{t['samples']:,}")])
        table(data(R / "joint256/词典对比.csv"))
        st.caption("检索图库固定 5000 张，两套词典均为 256 词。联合训练后重排首位命中不变，前五多命中一个位置，mAP 略降。")
    st.info("mAP 综合评价所有相关图的排名。先在每个相关位置计算查准率，取平均得到本次 AP，再对正查询取平均。")


def robustness():
    panel("泛化与规模测试", "分别考察拍摄条件变化和图库干扰。两组实验都使用 256 词，固定验证前 20 张。")
    mode = st.radio("实验类型", ["拍摄条件", "图库扩展", "误检复盘"], horizontal=True, label_visibility="collapsed")
    if mode == "拍摄条件":
        d = data(GEN / "by_group.csv").set_index(["group","mode"])
        gen = data(GEN / "annotations/queries.csv").set_index("query_id")
        total = d.loc[("all_positive","on")]
        metrics([("新实拍查询", int(total.n)), ("重排首位命中率",f"{total.top1:.2%}"),
                 ("重排前五查准率",f"{total.precision_at_5:.2%}")])
        for col, key, name in zip(st.columns(3), ["poster_03_occlusion","book_01_lowlight","book_04_blur"],
                                  ["严重遮挡","弱光","模糊"]):
            g = gen.loc[key,"group"]
            with col:
                st.markdown(f"#### {name}")
                st.caption(f"首位命中　初排 {int(d.loc[(g,'off'),'top1_hits'])}/12　重排 {int(d.loc[(g,'on'),'top1_hits'])}/12")
                if resolve_project_path(gen.loc[key,"relative_path"]).is_file():
                    app._show_query_preview(resolve_project_path(gen.loc[key,"relative_path"]).read_bytes(), None, False)
        st.caption("同一批 12 个目标，每种条件各拍一张。模糊组首位命中最低。此处测试的是已知目标的新照片。")
    elif mode == "图库扩展":
        df = data(R / "scale5000/summary.csv")
        y = st.selectbox("比较指标", ["mAP","前五查准率","首位命中率","在线耗时"])
        field = {"mAP":"mAP","前五查准率":"precision5","首位命中率":"top1","在线耗时":"online_ms"}[y]
        df["top1"] /= 36
        view = df.pivot(index="size", columns="mode", values=field).reset_index().rename(
            columns={"size":"图库张数","off":"初排","on":"几何重排"})
        plot(view, "图库张数", ["初排","几何重排"], y!="在线耗时")
        view["前20召回率"] = df[df["mode"]=="on"].recall20.to_numpy()
        table(view, ["前20召回率"] + ([] if y=="在线耗时" else ["初排","几何重排"]))
        st.caption("原有 120 张图训练词典，逐档加入 Food500Cap 食物照片并重算 IDF。每档各测一轮，时间单位为毫秒。")
    else:
        d = data(R / "scale5000/details.csv")
        errors = d[(d["size"]==5000) & (d["mode"]=="on") & (d.top1==0)]
        st.markdown("#### 5000 张图库下，哪些目标未能排到第一位？")
        table(errors[["query","first","hits20","food20"]].rename(columns={"query":"查询","first":"首张正确图排名","hits20":"前20相关图","food20":"前20干扰图"}))
        key = st.selectbox("查看误检", errors["query"].tolist())
        ranks = data(R / "scale5000/verification.csv")
        ranks = ranks[(ranks["size"]==5000) & (ranks["query"]==key)]
        first = ranks[ranks.final==1].iloc[0]
        cols = st.columns(3)
        for col, label, path in zip(cols, ["查询照片","实际第一名","同目标参考图"],
                [f"data/queries/{key}.jpg",first.id,f"data/gallery/{key.rsplit('_',1)[0]}/01.jpg"]):
            with col:
                st.markdown(f"**{label}**")
                img = resolve_project_path(path)
                if img.is_file():
                    app._show_query_preview(img.read_bytes(), None, False)
                else:
                    st.caption("本地未准备该图片")
        st.info("前 20 名没有正确图片，几何重排无法找回。" if not ranks.relevant.any()
                else "正确图片已入选，但都未通过验证。可在实时检索中测试增强重试。")


def main():
    st.set_page_config(page_title="图像检索系统 · 计算机视觉课程设计", layout="wide")
    st.markdown("""<style>
    .block-container{padding-top:3.6rem;max-width:1480px;padding-bottom:3rem}
    h1,h2,h3,h4,[data-testid="stMetricValue"]{color:#073974}
    [data-testid="stMetricValue"]{font-size:1.65rem;font-weight:650}
    [data-testid="stSidebar"]{background:#f0f6fc}
    button[kind="primary"]{background:#06478e;border-color:#06478e}
    </style>""", unsafe_allow_html=True)
    st.sidebar.markdown("### 北京邮电大学")
    st.sidebar.caption("计算机视觉课程设计")
    st.title("图像检索系统")
    page = st.radio("页面", ["实时检索","算法对比","泛化与规模测试"], horizontal=True, label_visibility="collapsed")
    st.divider()
    try:
        if page == "实时检索":
            live()
        else:
            st.sidebar.info("本页展示已保存的实测结果，实时检索参数不会改变这些数据。")
            (algorithms if page == "算法对比" else robustness)()
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"数据读取失败，请检查实验文件。{exc}")


if __name__ == "__main__":
    main()
