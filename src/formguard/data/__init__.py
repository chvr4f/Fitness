"""Dataset tooling: converters from public datasets into FormGuard's common formats.

Two output formats:

* **Rep samples** (:mod:`formguard.data.samples`): per-rep COCO-17 keypoint sequences resampled
  to a fixed length, with label, view and subject id. Used to train/evaluate form classifiers.
* **YOLO pose** (:mod:`formguard.data.yolo_pose`): images + labels for pose-model fine-tuning.
"""
