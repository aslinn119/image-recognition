"""Run after building A's k128/k256/k512 indices. Uses the team's evaluate() exporter."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from image_retrieval.config import load_config
from image_retrieval.evaluate import evaluate
from image_retrieval.verification import _read_formal_features


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def signature(rows):
    return [(r["query_id"], r["mode"], r["rank"], r["image_id"], r["status"],
             r["matches"], r["inliers"]) for r in rows]


def main(out):
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    annotations = ROOT / "data/annotations"
    manifest = json.loads((ROOT / "results/A/experiment_manifest.json").read_text(encoding="utf-8-sig"))
    for name, meta in manifest["annotations"].items():
        assert hashlib.sha256((annotations / name).read_bytes()).hexdigest() == meta["sha256"], name
    rows = []
    default_threads = cv2.getNumThreads()
    for k in (128, 256, 512):
        archive = ROOT / f"results/A/k{k}"
        reference_index = json.loads((archive / "build_metadata.json").read_text(encoding="utf-8-sig"))
        local_index = ROOT / reference_index["config"]["paths"]["cache"] / "index"
        for name in ("vocabulary.npy", "gallery_counts.npy", "gallery.csv"):
            assert hashlib.sha256((local_index / name).read_bytes()).hexdigest() == reference_index["file_hashes"][name], (k, name)
        historical = signature(read_rows(archive / "rankings.csv"))
        baseline = None
        for run, profiles in enumerate([("baseline","tuned"),("tuned","baseline")],1):
            for profile in profiles:
                tuned = profile == "tuned"
                cfg = load_config(ROOT / f"configs/experiments/k{k}.json")
                assert cfg == json.loads((archive / "config.json").read_text(encoding="utf-8-sig"))
                if tuned:
                    cfg["verification"].update(workers=4, reuse_gallery_features=True, formal_gallery_cache=True)
                cv2.setNumThreads(min(8,cv2.getNumberOfCPUs()) if tuned else default_threads)
                _read_formal_features.cache_clear()
                folder = out / f"k{k}" / f"run{run}_{profile}"
                summary = evaluate(annotations/"queries.csv", annotations/"qrels.csv",
                                   Path(cfg["paths"]["cache"])/"index",cfg,folder)
                rank = signature(read_rows(folder / "rankings.csv"))
                if baseline is None:
                    baseline = rank
                assert rank == baseline and len(rank)==36*20*2
                for mode, metrics in summary["modes"].items():
                    rows.append(dict(k=k,run=run,profile=profile,mode=mode,opencv_threads=cv2.getNumThreads(),
                                     queries=summary["query_count"],top1=metrics["top1"],
                                     mAP=metrics["mAP"],precision_at_5=metrics["precision_at_5"],online_ms=metrics["mean_online_ms"],
                                     matches_archived_rankings=rank==historical))
                print(k,run,profile,rank==historical,round(summary["modes"]["on"]["mean_online_ms"],2),flush=True)
    with (out/"comparison.csv").open("w",encoding="utf-8-sig",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main(Path(sys.argv[1]))
