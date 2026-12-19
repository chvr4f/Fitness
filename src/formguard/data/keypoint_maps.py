"""Mappings from other skeleton layouts to COCO-17 (index -1 = joint not available).

Left/right always mean the *person's* left/right, as in COCO and MediaPipe.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from formguard.keypoints import KP, NUM_KEYPOINTS

FloatArray = NDArray[np.float64]

#: For each COCO-17 joint, the MediaPipe Pose (33 landmarks) index.
MEDIAPIPE33_TO_COCO17: tuple[int, ...] = (
    0,  # nose
    2,  # left eye (MediaPipe 1/2/3 = left eye inner/centre/outer)
    5,  # right eye
    7,  # left ear
    8,  # right ear
    11,  # left shoulder
    12,  # right shoulder
    13,  # left elbow
    14,  # right elbow
    15,  # left wrist
    16,  # right wrist
    23,  # left hip
    24,  # right hip
    25,  # left knee
    26,  # right knee
    27,  # left ankle
    28,  # right ankle
)

#: For each COCO-17 joint, the Penn Action (13 joints) index. Penn has a single "head" joint and
#: no eyes/ears/nose, so the five face points are left unannotated rather than guessed.
#:
#: Penn's joint order is head, then RIGHT before LEFT for every pair (index 1 = right shoulder,
#: 2 = left shoulder, ...). This was measured, not taken from the dataset (its README gives no
#: joint order): on Penn's squat/push-up test videos, the pretrained COCO model agrees with the
#: labels at a median PCK@0.1 of 0.90/0.80 with this order and 0.21/0.50 with left-first, and
#: the same holds for front, side and *back* views, so it is the index order, not a
#: viewer-centred left/right.
PENN13_TO_COCO17: tuple[int, ...] = (
    -1,  # nose
    -1,  # left eye
    -1,  # right eye
    -1,  # left ear
    -1,  # right ear
    2,  # left shoulder
    1,  # right shoulder
    4,  # left elbow
    3,  # right elbow
    6,  # left wrist
    5,  # right wrist
    8,  # left hip
    7,  # right hip
    10,  # left knee
    9,  # right knee
    12,  # left ankle
    11,  # right ankle
)

assert len(MEDIAPIPE33_TO_COCO17) == len(PENN13_TO_COCO17) == NUM_KEYPOINTS
assert MEDIAPIPE33_TO_COCO17[KP.L_HIP] == 23 and PENN13_TO_COCO17[KP.R_ANKLE] == 11


def remap(
    keypoints: FloatArray, visibility: FloatArray, mapping: tuple[int, ...]
) -> tuple[FloatArray, FloatArray]:
    """Reorder ``(..., J, 2)`` keypoints and ``(..., J)`` visibility into COCO-17.

    Unmapped joints (-1) get NaN coordinates and visibility 0.
    """
    kp = np.asarray(keypoints, dtype=np.float64)
    vis = np.asarray(visibility, dtype=np.float64)
    out_kp = np.full((*kp.shape[:-2], NUM_KEYPOINTS, 2), np.nan)
    out_vis = np.zeros((*vis.shape[:-1], NUM_KEYPOINTS))
    for coco_idx, src_idx in enumerate(mapping):
        if src_idx < 0:
            continue
        out_kp[..., coco_idx, :] = kp[..., src_idx, :]
        out_vis[..., coco_idx] = vis[..., src_idx]
    return out_kp, out_vis
