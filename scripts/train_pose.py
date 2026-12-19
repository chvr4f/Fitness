"""Fine-tune the pose model on the gym pose set (Phase 3).

    uv run python scripts/prepare_pose_data.py          # once: build data/pose/gym_pose
    uv run python scripts/train_pose.py --variant all   # full, frozen and labels_only in turn
    uv run python scripts/train_pose.py --variant full  # one variant
    uv run python scripts/train_pose.py --variant full --resume   # continue an interrupted run
    uv run python scripts/train_pose.py --variant all --batch 16  # if the GPU runs out of memory
    uv run python scripts/train_pose.py --variant all --workers 0 # Windows "paging file too small"

Variants and hyperparameters are in configs/pose_finetune.yaml (`device: auto` picks an NVIDIA
GPU, then the Apple GPU, then the CPU). Ultralytics writes each run (weights, curves, plots) to
runs/pose/<variant>/; the best weights are copied to models/formguard-pose-<variant>.pt and the
per-epoch metrics to reports/pose_eval/train_<variant>.csv.
"""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

from formguard.config import REPO_ROOT
from formguard.pose_finetune import (
    DEFAULT_FINETUNE_CONFIG,
    FinetuneConfig,
    load_finetune_config,
    pick_device,
    repo_path,
    resolved_dataset_yaml,
)

REPORT_DIR = REPO_ROOT / "reports" / "pose_eval"


def train_variant(cfg: FinetuneConfig, variant: str, args: argparse.Namespace) -> None:
    """Train one variant (or resume it) and copy its best weights and metrics."""
    from ultralytics import YOLO  # heavy import

    data_yaml = resolved_dataset_yaml(cfg.variants[variant].data, repo_path(cfg.project))
    train_args = cfg.train_args(variant, data_yaml)
    train_args["device"] = pick_device(args.device or cfg.device)
    if args.epochs:
        train_args["epochs"] = args.epochs
    if args.batch:
        train_args["batch"] = args.batch
    if args.workers is not None:
        train_args["workers"] = args.workers
    train_args["fraction"] = args.fraction

    run_dir = Path(train_args["project"]) / variant
    start = time.perf_counter()
    if args.resume:
        last = run_dir / "weights" / "last.pt"
        if not last.exists():
            raise SystemExit(f"Nothing to resume: {last} not found")
        print(f"Resuming {variant} from {last} (same settings as the interrupted run)")
        YOLO(str(last)).train(resume=True)
    else:
        print(f"Fine-tuning {cfg.base_model} ({variant}): {train_args}")
        YOLO(str(repo_path(cfg.base_model))).train(**train_args)
    minutes = (time.perf_counter() - start) / 60

    best = run_dir / "weights" / "best.pt"
    if not best.exists():
        raise SystemExit(f"Training finished but {best} was not written")
    target = cfg.weights_path(variant)
    shutil.copy2(best, target)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    if (run_dir / "results.csv").exists():
        shutil.copy2(run_dir / "results.csv", REPORT_DIR / f"train_{variant}.csv")
    print(f"\n{variant}: done in {minutes:.0f} min. Best weights: {target}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_FINETUNE_CONFIG)
    parser.add_argument("--variant", required=True, help="a variant name from the config, or 'all'")
    parser.add_argument("--epochs", type=int, help="override the variant's epochs (quick tests)")
    parser.add_argument("--batch", type=int, help="override the batch size (GPU memory)")
    parser.add_argument("--workers", type=int, help="override the data-loading processes (RAM)")
    parser.add_argument("--fraction", type=float, default=1.0, help="use part of the train set")
    parser.add_argument("--device", help="override the device (auto, 0, mps, cpu)")
    parser.add_argument(
        "--resume", action="store_true", help="continue an interrupted run from its last epoch"
    )
    args = parser.parse_args()

    cfg = load_finetune_config(args.config)
    variants = list(cfg.variants) if args.variant == "all" else [args.variant]
    unknown = [v for v in variants if v not in cfg.variants]
    if unknown:
        raise SystemExit(f"Unknown variant {unknown[0]!r}; choose from {sorted(cfg.variants)}")
    if args.resume and len(variants) > 1:
        raise SystemExit("--resume works on one variant at a time")
    for variant in variants:
        train_variant(cfg, variant, args)
    print("\nEvaluate with: uv run python scripts/eval_pose.py --coco configs/coco_pose_val.yaml")


if __name__ == "__main__":
    main()
