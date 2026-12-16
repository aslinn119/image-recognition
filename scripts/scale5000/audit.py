"""只读复核已提交的完整排名，不依赖外部图片或特征缓存。"""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

root = Path(__file__).resolve().parents[2]
a = root / "results/scale5000"
b = root / "results/joint256"


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def audit():
    ids = [r["image_id"] for r in read(a / "gallery.csv")]
    assert len(ids) == len(set(ids)) == 5000
    assert ids[120:] == [r["image_id"] for r in read(a / "manifest.csv")]
    truth = {}
    for r in read(root / "data/annotations/qrels.csv"):
        if int(r["relevant"]):
            truth.setdefault(r["query_id"], set()).add(ids.index(r["image_id"]))
    assert len(truth) == 36 and all(len(v) == 10 and max(v) < 120 for v in truth.values())
    meta = json.loads((b / "training.json").read_text())
    for n in (120, 5000):
        vocab = np.load(b / f"vocabulary{n}.npy", allow_pickle=False)
        assert vocab.shape == (256, 128) and np.isfinite(vocab).all()
        assert hashlib.sha256(vocab.tobytes()).hexdigest() == meta[f"hash{n}"]
    for folder, expected in ((a, 360), (b, 288)):
        with np.load(folder / "rankings.npz", allow_pickle=False) as ranks:
            keys = set()
            for row in read(folder / "summary.csv"):
                n = int(row["size"])
                prefix = str(n) if folder == a else row["trial"] + "_" + row["train"]
                scores = []
                for q, targets in truth.items():
                    key = f"{prefix}_{row['mode']}_{q}"
                    order = ranks[key]
                    keys.add(key)
                    assert np.array_equal(np.sort(order), np.arange(n))
                    assert np.array_equal(order[20:], ranks[f"{prefix}_off_{q}"][20:])
                    if folder == b and row["trial"] == "2":
                        assert np.array_equal(order, ranks["1" + key[1:]])
                    p = np.flatnonzero(np.isin(order, list(targets))) + 1
                    scores.append([p[0] == 1, sum(p <= 5), sum(p <= 20), np.mean(np.arange(1, 11) / p)])
                top, hits, recall, ap = np.sum(scores, axis=0)
                values = [float(row[k]) for k in ("top1", "hits5", "precision5", "recall20", "mAP")]
                assert np.allclose([top, hits, hits / 180, recall / 360, ap / 36], values)
            assert keys == set(ranks.files) and len(keys) == expected
            print(folder.name, len(keys), "rankings OK")


if __name__ == "__main__":
    audit()
