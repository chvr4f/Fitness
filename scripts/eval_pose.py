"""Compare pose models (pretrained vs fine-tuned) on held-out data (Phase 3).

    uv run python scripts/eval_pose.py                       # every model found in models/
    uv run python scripts/eval_pose.py --model full=models/formguard-pose-full.pt
    uv run python scripts/eval_pose.py --coco configs/coco_pose_val.yaml   # forgetting check
    uv run python scripts/eval_pose.py --video clip.mp4:pushup              # downstream check

For each model, on the gym pose test split (videos never seen in training):
  - OKS mAP50-95 / mAP50 (Ultralytics validator, COCO keypoint sigmas; unlabelled points ignored)
  - detection rate, PCK@0.05/0.1/0.2 per keypoint and per exercise, "usable" PCK (confident
    enough for the live pipeline), and the error of the angles/ratios the form rules use
  - mean inference time
Optionally the same on COCO val2017 (does fine-tuning forget general poses?) and the live
pipeline's verdicts on video files. Results go to reports/pose_eval/.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from formguard.config import REPO_ROOT, FormGuardConfig, load_config
from formguard.data.yolo_pose import MANIFEST_NAME, read_labels, read_manifest
from formguard.pipeline import FormGuardPipeline
from formguard.pose import PoseEstimator
from formguard.pose_eval import PoseEvaluation, person_from_label
from formguard.pose_finetune import repo_path, resolved_dataset_yaml
from formguard.video import VideoFileSource

REPORT_DIR = REPO_ROOT / "reports" / "pose_eval"
RUNS_DIR = REPO_ROOT / "runs" / "pose"  # resolved dataset YAMLs + Ultralytics val outputs
PRETRAINED = ("pretrained", "models/yolo26n-pose.pt")
MIN_LABELLED = 4  # people with fewer labelled keypoints are skipped (too small / cropped)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--model", action="append", default=[], help="name=weights (repeatable)")
    p.add_argument("--data", default="configs/gym_pose.yaml", help="gym pose dataset YAML")
    p.add_argument("--split", default="test")
    p.add_argument("--coco", help="optional general-pose dataset YAML (COCO val2017)")
    p.add_argument("--video", action="append", default=[], help="path:exercise (repeatable)")
    p.add_argument("--device", default="mps")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--limit", type=int, default=0, help="only N images per dataset (quick run)")
    p.add_argument("--out", type=Path, default=REPORT_DIR)
    p.add_argument(
        "--chart",
        default="pretrained,full,frozen",
        help="models in the per-keypoint chart (at most 3; all models are in the tables)",
    )
    return p.parse_args()


def models_to_compare(specs: list[str]) -> list[tuple[str, str]]:
    if specs:
        pairs = [tuple(s.split("=", 1)) for s in specs]
        if any(len(p) != 2 for p in pairs):
            raise SystemExit("--model must look like name=path/to/weights.pt")
        return [(n, w) for n, w in pairs]
    found = sorted((REPO_ROOT / "models").glob("formguard-pose-*.pt"))
    return [PRETRAINED, *((p.stem.removeprefix("formguard-pose-"), str(p)) for p in found)]


def estimator_for(cfg: FormGuardConfig, weights: str, device: str, imgsz: int) -> PoseEstimator:
    pose = dataclasses.replace(
        cfg.pose, model=weights, fallback_model=weights, device=device, imgsz=imgsz
    )
    return PoseEstimator(pose)


# --------------------------------------------------------------------------- dataset metrics


def ultralytics_metrics(
    weights: str, data_yaml: Path, split: str, args: argparse.Namespace, run_name: str
) -> dict[str, float]:
    from ultralytics import YOLO

    metrics = YOLO(str(repo_path(weights))).val(
        data=str(data_yaml),
        split=split,
        imgsz=args.imgsz,
        device=args.device,
        batch=16,
        plots=False,
        verbose=False,
        fraction=1.0,
        project=str(RUNS_DIR / "eval"),
        name=run_name,
        exist_ok=True,
    )
    return {
        "pose_map50_95": float(metrics.pose.map),
        "pose_map50": float(metrics.pose.map50),
        "box_map50": float(metrics.box.map50),
    }


def image_list(data_yaml: Path, split: str) -> tuple[Path, list[Path]]:
    """Dataset root and image paths of a split (a folder or a .txt list, as Ultralytics allows)."""
    data = yaml.safe_load(data_yaml.read_text())
    root = Path(data["path"])
    entry = root / data[split]
    if entry.suffix == ".txt":
        lines = [ln.strip() for ln in entry.read_text().splitlines() if ln.strip()]
        return root, [(root / ln).resolve() for ln in lines]
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return root, sorted(p for p in entry.rglob("*") if p.suffix.lower() in exts)


def label_path_for(image: Path) -> Path:
    parts = list(image.parts)
    i = len(parts) - 1 - parts[::-1].index("images")
    parts[i] = "labels"
    return Path(*parts).with_suffix(".txt")


def keypoint_metrics(
    estimator: PoseEstimator,
    data_yaml: Path,
    split: str,
    default_group: str,
    usable_conf: float,
    limit: int,
) -> tuple[dict[str, Any], float]:
    root, images = image_list(data_yaml, split)
    groups: dict[str, str] = {}
    if (root / MANIFEST_NAME).exists():
        groups = {r.image: f"{r.source}/{r.group}" for r in read_manifest(root / MANIFEST_NAME)}
    evaluation = PoseEvaluation(min_iou=0.5, usable_conf=usable_conf)
    times: list[float] = []
    used = 0
    for image_path in images:
        label_file = label_path_for(image_path)
        if not label_file.exists():
            continue  # no labelled person in this image
        frame = cv2.imread(str(image_path))
        if frame is None:
            continue
        h, w = frame.shape[:2]
        persons = [
            person_from_label(lb, w, h)
            for lb in read_labels(label_file)
            if int((lb.keypoints[:, 2] > 0).sum()) >= MIN_LABELLED
        ]
        if not persons:
            continue
        start = time.perf_counter()
        detections = estimator.detect(np.asarray(frame, dtype=np.uint8))
        times.append((time.perf_counter() - start) * 1000.0)
        rel = image_path.relative_to(root).as_posix() if image_path.is_relative_to(root) else ""
        evaluation.add(persons, detections, groups.get(rel, default_group))
        used += 1
        if limit and used >= limit:
            break
    return evaluation.summary(), float(np.median(times)) if times else math.nan


# --------------------------------------------------------------------------- downstream videos


def video_verdicts(cfg: FormGuardConfig, estimator: PoseEstimator, spec: str) -> dict[str, Any]:
    path, _, exercise = spec.rpartition(":")
    if not path or not exercise:
        raise SystemExit("--video must look like path/to/clip.mp4:squat")
    pipeline = FormGuardPipeline(cfg, estimator, exercise=exercise)
    source = VideoFileSource(path)
    while True:
        ok, frame, t = source.read()
        if not ok or frame is None:
            break
        pipeline.process_frame(frame, t)
    source.release()
    reps = pipeline.session.results
    return {
        "video": Path(path).name,
        "exercise": exercise,
        "reps": len(reps),
        "labels": [";".join(lb.value for lb in r.labels) for r in reps],
        "scores": [round(r.score, 1) for r in reps],
    }


# --------------------------------------------------------------------------- report


def fmt(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}" if isinstance(value, float) and math.isfinite(value) else "-"


def markdown_report(results: dict[str, Any]) -> str:
    models = list(results["models"])
    lines = ["# Pose fine-tuning: evaluation", ""]
    lines += [
        f"Split `{results['split']}` of `{results['data']}`; image size {results['imgsz']}.",
        f"Inference is the median time per image on `{results['device']}`, after a warm-up "
        "(the live demo's CPU frame rate is measured separately).",
        "",
    ]
    for dataset in ("gym", "coco"):
        if not any(dataset in results["models"][m] for m in models):
            continue
        title = "Gym test set (held-out videos)" if dataset == "gym" else "COCO val2017 (general)"
        lines += [f"## {title}", ""]
        header = (
            "| Model | OKS mAP50-95 | OKS mAP50 | Detected | PCK@0.05 | PCK@0.1 | PCK@0.2 "
            "| Usable PCK@0.1 | Inference |"
        )
        lines += [header, "|---" * 9 + "|"]
        for m in models:
            r = results["models"][m].get(dataset)
            if r is None:
                continue
            a = r["keypoints"]["all"]
            lines.append(
                f"| {m} | {fmt(r['oks']['pose_map50_95'])} | {fmt(r['oks']['pose_map50'])} "
                f"| {fmt(a['detection_rate'])} | {fmt(a['pck@0.05'])} | {fmt(a['pck@0.1'])} "
                f"| {fmt(a['pck@0.2'])} | {fmt(a['usable_pck@0.1'])} "
                f"| {fmt(r['inference_ms'], 1)} ms |"
            )
        lines.append("")
        groups = [g for g in results["models"][models[0]][dataset]["keypoints"] if g != "all"]
        if dataset == "gym" and groups:
            lines += [
                "PCK@0.1 per group:",
                "",
                "| Model | " + " | ".join(groups) + " |",
                "|---|" + "---|" * len(groups),
            ]
            for m in models:
                kp = results["models"][m][dataset]["keypoints"]
                lines.append(f"| {m} | " + " | ".join(fmt(kp[g]["pck@0.1"]) for g in groups) + " |")
            lines.append("")
        feats = results["models"][models[0]][dataset]["keypoints"]["all"]["features"]
        if feats:
            lines += [
                "Mean absolute error of the rule features (lower is better):",
                "",
                "| Model | " + " | ".join(f"{n} ({feats[n]['unit']})" for n in feats) + " |",
                "|---|" + "---|" * len(feats),
            ]
            for m in models:
                f = results["models"][m][dataset]["keypoints"]["all"]["features"]
                lines.append(
                    f"| {m} | "
                    + " | ".join(fmt(f.get(n, {}).get("mae", math.nan), 2) for n in feats)
                    + " |"
                )
            lines.append("")
    if any("videos" in results["models"][m] for m in models):
        lines += ["## Live pipeline on video clips", ""]
        lines += ["| Model | Video | Reps | Labels | Scores |", "|---" * 5 + "|"]
        for m in models:
            for v in results["models"][m].get("videos", []):
                labels = ", ".join(v["labels"]) or "-"
                scores = ", ".join(map(str, v["scores"])) or "-"
                lines.append(
                    f"| {m} | {v['video']} ({v['exercise']}) | {v['reps']} | {labels} | {scores} |"
                )
        lines.append("")
    return "\n".join(lines)


SERIES = ("#257de0", "#f47230", "#00b894")  # categorical slots 1-3 (validated palette)
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e5e5e5"


def plot_pck_per_keypoint(per_model: dict[str, dict[str, float]], path: Path, alpha: float) -> None:
    """Dot plot: one row per keypoint, one dot per model (x axis zoomed to the data)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = list(per_model)[: len(SERIES)]
    keypoints = [k for k in per_model[models[0]] if all(k in per_model[m] for m in models)]
    values = np.array([[per_model[m][k] for k in keypoints] for m in models])
    lo = max(0.0, math.floor((np.nanmin(values) - 0.02) * 20) / 20)

    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(keypoints) + 1.4), dpi=150)
    y = np.arange(len(keypoints))[::-1]
    for row in range(len(keypoints)):  # thin grey line from the lowest to the highest model
        col = values[:, row]
        ax.plot([np.nanmin(col), np.nanmax(col)], [y[row]] * 2, color=GRID, lw=2, zorder=1)
    offsets = (np.arange(len(models)) - (len(models) - 1) / 2) * 0.22  # equal values stay visible
    for i, m in enumerate(models):
        ax.scatter(
            values[i],
            y + offsets[i],
            s=64,
            color=SERIES[i],
            edgecolors="white",
            linewidths=1.5,
            zorder=3,
            label=m,
        )
    ax.set_yticks(y, [k.replace("_", " ") for k in keypoints], color=TEXT, fontsize=9)
    ax.set_xlim(lo, 1.015)
    ax.set_xlabel(
        f"PCK@{alpha} (share of keypoints within {alpha:g} x person size)", color=TEXT_2, fontsize=9
    )
    ax.tick_params(axis="x", colors=TEXT_2, labelsize=8.5)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_title(
        "Keypoint accuracy on held-out gym videos", color=TEXT, fontsize=11, loc="left", pad=26
    )
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.0),
        ncol=len(models),
        frameon=False,
        fontsize=9,
        labelcolor=TEXT,
        borderaxespad=0.2,
        handletextpad=0.3,
        columnspacing=1.2,
    )
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- main


def main() -> None:
    args = parse_args()
    cfg = load_config()
    args.out.mkdir(parents=True, exist_ok=True)
    gym_yaml = resolved_dataset_yaml(args.data, RUNS_DIR)
    coco_yaml = resolved_dataset_yaml(args.coco, RUNS_DIR) if args.coco else None

    results: dict[str, Any] = {
        "data": args.data,
        "split": args.split,
        "imgsz": args.imgsz,
        "device": args.device,
        "models": {},
    }
    for name, weights in models_to_compare(args.model):
        print(f"\n=== {name}: {weights}")
        est = estimator_for(cfg, weights, args.device, args.imgsz)
        est.warmup()  # the first inference on a device is slow: keep it out of the timing
        entry: dict[str, Any] = {"weights": weights}
        kp, ms = keypoint_metrics(est, gym_yaml, args.split, "gym", cfg.pose.kpt_conf, args.limit)
        entry["gym"] = {
            "oks": ultralytics_metrics(weights, gym_yaml, args.split, args, f"{name}_gym"),
            "keypoints": kp,
            "inference_ms": ms,
        }
        print(
            f"gym: OKS mAP50-95 {entry['gym']['oks']['pose_map50_95']:.3f}, "
            f"PCK@0.1 {kp['all']['pck@0.1']:.3f}"
        )
        if coco_yaml is not None:
            kp, ms = keypoint_metrics(est, coco_yaml, "val", "coco", cfg.pose.kpt_conf, args.limit)
            entry["coco"] = {
                "oks": ultralytics_metrics(weights, coco_yaml, "val", args, f"{name}_coco"),
                "keypoints": kp,
                "inference_ms": ms,
            }
            print(f"coco: OKS mAP50-95 {entry['coco']['oks']['pose_map50_95']:.3f}")
        if args.video:
            entry["videos"] = [video_verdicts(cfg, est, v) for v in args.video]
        results["models"][name] = entry

    (args.out / "results.json").write_text(json.dumps(results, indent=2))
    (args.out / "pose_eval.md").write_text(markdown_report(results))
    chart = [m for m in args.chart.split(",") if m in results["models"]] or list(results["models"])
    per_model = {
        m: results["models"][m]["gym"]["keypoints"]["all"]["pck@0.1_per_keypoint"]
        for m in chart[: len(SERIES)]
    }
    plot_pck_per_keypoint(per_model, args.out / "pck_per_keypoint.png", 0.1)
    print(f"\nWrote {args.out / 'pose_eval.md'}, results.json and pck_per_keypoint.png")


if __name__ == "__main__":
    main()
