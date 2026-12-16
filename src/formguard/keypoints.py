"""COCO-17 keypoint layout shared by the whole project."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum, StrEnum


class KP(IntEnum):
    """Indices of the 17 COCO keypoints, as predicted by YOLO pose models."""

    NOSE = 0
    L_EYE = 1
    R_EYE = 2
    L_EAR = 3
    R_EAR = 4
    L_SHOULDER = 5
    R_SHOULDER = 6
    L_ELBOW = 7
    R_ELBOW = 8
    L_WRIST = 9
    R_WRIST = 10
    L_HIP = 11
    R_HIP = 12
    L_KNEE = 13
    R_KNEE = 14
    L_ANKLE = 15
    R_ANKLE = 16


NUM_KEYPOINTS = len(KP)

# Index of the mirrored keypoint for each keypoint (used for horizontal-flip augmentation).
FLIP_IDX: tuple[int, ...] = (0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15)


class Side(StrEnum):
    """A body side (the athlete's own left/right as labelled by the pose model)."""

    LEFT = "left"
    RIGHT = "right"

    @property
    def other(self) -> Side:
        return Side.RIGHT if self is Side.LEFT else Side.LEFT


@dataclass(frozen=True)
class BodySide:
    """The four joints of one body side used for squat geometry."""

    shoulder: KP
    hip: KP
    knee: KP
    ankle: KP

    @property
    def indices(self) -> list[int]:
        return [int(self.shoulder), int(self.hip), int(self.knee), int(self.ankle)]


BODY_SIDES: dict[Side, BodySide] = {
    Side.LEFT: BodySide(KP.L_SHOULDER, KP.L_HIP, KP.L_KNEE, KP.L_ANKLE),
    Side.RIGHT: BodySide(KP.R_SHOULDER, KP.R_HIP, KP.R_KNEE, KP.R_ANKLE),
}

# Skeleton edges as (joint_a, joint_b, segment group); the group drives overlay colouring.
SKELETON: tuple[tuple[KP, KP, str], ...] = (
    (KP.NOSE, KP.L_EYE, "head"),
    (KP.NOSE, KP.R_EYE, "head"),
    (KP.L_EYE, KP.L_EAR, "head"),
    (KP.R_EYE, KP.R_EAR, "head"),
    (KP.L_SHOULDER, KP.L_ELBOW, "arm"),
    (KP.L_ELBOW, KP.L_WRIST, "arm"),
    (KP.R_SHOULDER, KP.R_ELBOW, "arm"),
    (KP.R_ELBOW, KP.R_WRIST, "arm"),
    (KP.L_SHOULDER, KP.R_SHOULDER, "torso"),
    (KP.L_SHOULDER, KP.L_HIP, "torso"),
    (KP.R_SHOULDER, KP.R_HIP, "torso"),
    (KP.L_HIP, KP.R_HIP, "torso"),
    (KP.L_HIP, KP.L_KNEE, "thigh"),
    (KP.R_HIP, KP.R_KNEE, "thigh"),
    (KP.L_KNEE, KP.L_ANKLE, "shin"),
    (KP.R_KNEE, KP.R_ANKLE, "shin"),
)
