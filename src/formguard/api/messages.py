"""The messages between the page and the server. ``web/src/protocol.ts`` mirrors this file.

Page to server, over the WebSocket ``/api/live``:

* text: one of the JSON commands below, ``start`` first;
* binary: one picture, as an 8-byte little-endian float (the page's clock, in seconds) followed by
  a JPEG. Every picture is answered with one ``frame`` message, in order.

Pictures are analysed in memory and dropped. Only numbers, labels and texts are sent back.
"""

from __future__ import annotations

import math
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

# ---------------------------------------------------------------- page -> server


class _Command(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Start(_Command):
    """Begin a set. Sent once, before the first picture."""

    type: Literal["start"]
    exercise: Literal["squat", "pushup"]
    goal: Annotated[int, Field(ge=1, le=1000)] | None = None


class Resume(_Command):
    """Pictures continue after a pause: the time in between does not count."""

    type: Literal["resume"]


class Finish(_Command):
    """End the set and ask for the summary."""

    type: Literal["finish"]


Command = Annotated[Start | Resume | Finish, Field(discriminator="type")]
COMMANDS: TypeAdapter[Start | Resume | Finish] = TypeAdapter(Command)

# ---------------------------------------------------------------- server -> page


class CueMessage(TypedDict):
    kind: str
    text: str
    priority: int
    interrupts: bool
    urgent: bool  # useless when late


class ChecksMessage(TypedDict):
    body: bool
    view: bool
    still: bool


class RepMessage(TypedDict):
    index: int
    score: int
    faults: list[str]  # form labels, the costliest first; empty = good rep
    feedback: str  # what to show for the costliest fault, or "Good rep"


class FrameMessage(TypedDict):
    type: Literal["frame"]
    keypoints: list[tuple[float, float] | None] | None  # 17, as shares of the picture's size
    bad: list[str]  # skeleton segment groups to mark (see keypoints.SKELETON)
    good: list[str]
    badJoints: list[int]
    person: bool
    checks: ChecksMessage
    ready: bool  # reps are being counted
    depth: float | None  # 0 at the top, 1 at the target depth
    warning: str | None  # a fault happening right now
    count: int
    average: int | None
    rep: RepMessage | None  # set on the picture where a rep ends
    cues: list[CueMessage]
    inferenceMs: float | None


class MistakeMessage(TypedDict):
    label: str
    count: int
    title: str
    text: str


class SummaryMessage(TypedDict):
    type: Literal["summary"]
    exercise: str
    goal: int | None
    reps: list[RepMessage]
    average: int | None
    mistake: MistakeMessage | None  # the most common one
    spoken: str | None


class ErrorMessage(TypedDict):
    type: Literal["error"]
    message: str


ServerMessage = FrameMessage | SummaryMessage | ErrorMessage


def number(value: float, digits: int = 3) -> float | None:
    """JSON has no NaN: a missing measurement becomes ``null``."""
    return round(float(value), digits) if math.isfinite(value) else None
