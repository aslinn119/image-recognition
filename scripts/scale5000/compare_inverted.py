"""Compare exact TF-IDF scoring on nested galleries. Run after scale5000/build.py."""
from build import (np, cv2, R, F, V, root, idx, cfg, out, read, voc, sha,
                   GalleryEntry, GalleryIndex, load_index, now)
import os
import csv
import json
from pathlib import Path
from statistics import mean
from image_retrieval.metrics import average_precision
from image_retrieval.inverted import InvertedIndex

cv2.setNumThreads(8)
src = Path(os.getenv("SCALE_CACHE", out))
dest = root / "cache" / "inverted_comparison"
dest.mkdir(exist_ok=True)
base = load_index(idx)
assert sha(voc.tobytes()) == json.loads((src / "build.json").read_text())["vocabulary_sha256"]
items = read(src / "manifest.csv")
counts = np.vstack([base.counts, np.load(src / "counts.npy")])
entries = base.entries + [GalleryEntry(r["image_id"], r["image_id"], "ok", int(r["features"])) for r in items]
assert counts.shape == (len(entries), 256) == (5000, 256)
annotations = root / "data/annotations"
truth = {}
for row in read(annotations / "qrels.csv"):
    if int(row["relevant"]):
        truth.setdefault(row["query_id"], set()).add(row["image_id"])
queries = {}
for row in read(annotations / "queries.csv"):
    features = F.extract_features(root / row["relative_path"], cfg)
    assert features.status == "ok"
    queries[row["query_id"]] = V.encode_counts(features.descriptors, voc)
assert len(queries) == 36
summary, details = [], []
for n in (120, 500, 1000, 2000, 5000):
    index = GalleryIndex(voc, counts[:n], entries[:n], dict(config=cfg))
    model = R.build_retrieval_model(index, cfg)
    start = now()
    model.inverted = InvertedIndex.build(model.gallery_vectors)
    build_ms = (now() - start) * 1000
    posts = model.inverted
    for i, (qid, tf) in enumerate(queries.items()):
        q = R._normalize(tf * model.idf)
        names = ["dense", "inverted"]
        scores = {name: R.score_gallery(model, q, name) for name in names}
        error = float(np.max(np.abs(scores["dense"] - scores["inverted"])))
        assert error < 1e-10
        expected = R.rank_scores(scores["dense"], index.entries)
        for repeat in range(4):
            if (i + repeat) % 2:
                names = ["inverted", "dense"]
            else:
                names = ["dense", "inverted"]
            for name in names:
                start = now()
                s = R.score_gallery(model, q, name)
                mid = now()
                order = R.rank_scores(s, index.entries)
                end = now()
                ids = [entries[j].image_id for j in order]
                relevant = truth[qid]
                details.append(dict(size=n, backend=name, query=qid, trial=repeat+1,
                    score_ms=(mid-start)*1000, score_sort_ms=(end-start)*1000,
                    max_error=error, same_order=int(order == expected),
                    same20=int(order[:20] == expected[:20]), top1=int(ids[0] in relevant),
                    p5=len(relevant.intersection(ids[:5]))/5, ap=average_precision(ids, relevant)))
    for name in names:
        rows = [x for x in details if x['size'] == n and x['backend'] == name]
        stats = {key: mean(row[key] for row in rows) for key in
                 ('score_ms','score_sort_ms','same_order','same20','top1','p5','ap')}
        stats['mAP'] = stats.pop('ap')
        summary.append(dict(size=n, backend=name, density=len(posts.rows)/(n*len(voc)),
            array_bytes=posts.nbytes if name == 'inverted' else model.gallery_vectors.nbytes,
            extra_build_ms=build_ms if name == 'inverted' else 0,
            max_error=max(x['max_error'] for x in rows), **stats))
for file, data in [('summary', summary), ('details', details)]:
    with (dest / (file+'.csv')).open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=data[0])
        writer.writeheader()
        writer.writerows(data)
print(summary[-2:])
