"""Mix the pretrained and the fine-tuned pose model by averaging their weights (Phase 3).

    uv run python scripts/mix_pose.py               # choose the share on the val videos
    uv run python scripts/mix_pose.py --share 0.7   # use this share

Fine-tuning on gym videos improves gym poses but forgets part of what the pretrained model knows
about general photos. Averaging the two sets of weights keeps most of both, without training.
The share is chosen on the gym *validation* videos (`mix` in configs/pose_finetune.yaml); the
test videos and COCO are only used afterwards, by eval_pose.py.

Writes models/formguard-pose-mixed.pt and reports/pose_eval/mix.json.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
from typing import Any

from formguard.config import REPO_ROOT, load_config
from formguard.pose import PoseEstimator
from formguard.pose_eval import evaluate_split
from formguard.pose_finetune import (
    DEFAULT_FINETUNE_CONFIG,
    FinetuneConfig,
    choose_share,
    load_finetune_config,
    mix_weights,
    pick_device,
    repo_path,
    resolved_dataset_yaml,
)

REPORT_DIR = REPO_ROOT / "reports" / "pose_eval"


def save_mix(cfg: FinetuneConfig, share: float, path: Path) -> Path:
    """Write the mixed model; everything except the weights comes from the fine-tuned file."""
    from ultralytics import YOLO  # heavy import

    base: Any = YOLO(str(repo_path(cfg.base_model)))
    tuned: Any = YOLO(str(cfg.weights_path(cfg.mix.variant)))
    mixed = mix_weights(base.model.state_dict(), tuned.model.state_dict(), share)
    tuned.model.float().load_state_dict(mixed)
    path.parent.mkdir(parents=True, exist_ok=True)
    tuned.save(str(path))
    return path


def val_pck(weights: Path, data_yaml: Path, device: str, imgsz: int) -> float:
    """PCK@0.1 on the validation videos."""
    pose_cfg = load_config().pose
    estimator = PoseEstimator(
        dataclasses.replace(
            pose_cfg,
            model=str(weights),
            fallback_model=str(weights),
            device=device,
            imgsz=imgsz,
        )
    )
    summary, _ = evaluate_split(estimator.detect, data_yaml, "val", "val", pose_cfg.kpt_conf)
    return float(summary["all"]["pck@0.1"])


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_FINETUNE_CONFIG)
    parser.add_argument("--share", type=float, help="share of the fine-tuned weights (0-1)")
    parser.add_argument("--device", help="override the device (auto, 0, mps, cpu)")
    args = parser.parse_args()
    cfg = load_finetune_config(args.config)
    target = cfg.weights_path("mixed")
    if args.share is not None:
        if not 0 < args.share < 1:
            raise SystemExit("--share must be between 0 and 1")
        print(f"Wrote {save_mix(cfg, args.share, target)} (share {args.share}, not validated)")
        return

    runs = repo_path(cfg.project)
    data_yaml = resolved_dataset_yaml(cfg.mix.data, runs)
    device = pick_device(args.device or cfg.device)
    tuned_pck = val_pck(cfg.weights_path(cfg.mix.variant), data_yaml, device, cfg.imgsz)
    print(f"{cfg.mix.variant}: val PCK@0.1 {tuned_pck:.3f}")
    scores: dict[float, float] = {}
    for share in cfg.mix.shares:
        candidate = save_mix(cfg, share, runs / "mix" / f"share_{share}.pt")
        scores[share] = val_pck(candidate, data_yaml, device, cfg.imgsz)
        print(f"share {share}: val PCK@0.1 {scores[share]:.3f}")
    share = choose_share(scores, tuned_pck, cfg.mix.max_pck_loss)
    save_mix(cfg, share, target)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "variant": cfg.mix.variant,
        "share": share,
        "max_pck_loss": cfg.mix.max_pck_loss,
        "val_pck@0.1": {cfg.mix.variant: tuned_pck, **{str(s): p for s, p in scores.items()}},
    }
    (REPORT_DIR / "mix.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Chosen share: {share}. Wrote {target}")


if __name__ == "__main__":
    main()
