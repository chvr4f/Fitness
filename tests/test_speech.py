from __future__ import annotations

import threading
import time
from collections.abc import Callable

import pytest

from formguard.coach import Cue, CueKind
from formguard.config import VoiceConfig
from formguard.speech import (
    RELAXED_DELAY_FACTOR,
    CueQueue,
    PrintEngine,
    Speaker,
    espeak_command,
    make_engine,
    parse_mac_voices,
    say_command,
    windows_command,
)
from formguard.video import list_cameras


def cue(kind: CueKind, text: str = "x") -> Cue:
    return Cue(kind, text, 0.0)


def wait_for(predicate: Callable[[], bool], timeout: float = 2.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


# --------------------------------------------------------------------------- queue policy


def test_queue_says_most_important_first_then_oldest() -> None:
    q = CueQueue(max_delay_s=1.0)
    q.push(cue(CueKind.START, "start"), 0.0)
    q.push(cue(CueKind.TO_GO, "to go"), 0.0)
    q.push(cue(CueKind.SUMMARY, "summary"), 0.0)
    assert [q.pop(0.1).text for _ in range(3)] == ["summary", "start", "to go"]  # type: ignore[union-attr]
    assert q.pop(0.1) is None


def test_late_urgent_cues_are_dropped_but_announcements_wait_longer() -> None:
    q = CueQueue(max_delay_s=1.0)
    q.push(cue(CueKind.LIVE, "hips up"), 0.0)
    q.push(cue(CueKind.START, "push-ups"), 0.0)
    assert q.pop(1.5).text == "push-ups"  # type: ignore[union-attr]
    assert len(q) == 0
    q.push(cue(CueKind.SUMMARY, "set done"), 0.0)
    assert q.pop(RELAXED_DELAY_FACTOR * 1.0 - 0.01) is not None


def test_rep_count_clears_older_cues_and_setup_cues_replace_each_other() -> None:
    q = CueQueue(max_delay_s=1.0)
    q.push(cue(CueKind.SETUP, "step back"), 0.0)
    q.push(cue(CueKind.SETUP, "turn sideways"), 0.0)
    assert len(q) == 1
    q.push(cue(CueKind.LIVE, "hips up"), 0.0)
    q.push(cue(CueKind.REP, "1."), 0.0)
    q.push(cue(CueKind.REP, "2."), 0.0)
    assert [q.pop(0.0).text] == ["2."]  # type: ignore[union-attr]
    assert len(q) == 0


# --------------------------------------------------------------------------- engines


def test_engine_commands_pass_text_as_one_argument() -> None:
    assert say_command("3. Go lower", "Samantha", 190) == [
        "say",
        "-r",
        "190",
        "-v",
        "Samantha",
        "3. Go lower",
    ]
    assert say_command("-rf", "", 200)[-1] == "rf"  # never read as an option
    ps = windows_command("Don't stop", "Zira's voice", 180)
    assert ps[:2] == ["powershell", "-NoProfile"]
    assert "$s.Speak('Don''t stop')" in ps[-1] and "'Zira''s voice'" in ps[-1]
    assert "$s.Rate = 0" in ps[-1]
    assert espeak_command("/usr/bin/espeak-ng", "Hips up", 190) == [
        "/usr/bin/espeak-ng",
        "-s",
        "190",
        "Hips up",
    ]


def test_parse_mac_voice_list() -> None:
    listing = (
        "Albert              en_US    # Hello! My name is Albert.\n"
        "Eddy (English (UK)) en_GB    # Hello! My name is Eddy.\n"
        "Samantha            en_US    # Hello! My name is Samantha.\n"
    )
    assert parse_mac_voices(listing) == {"Albert", "Eddy (English (UK))", "Samantha"}


def test_missing_engine_falls_back_to_printing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("formguard.speech.shutil.which", lambda name: None)
    cfg = VoiceConfig(engine="espeak", voice="", rate_wpm=190, max_delay_s=1.0)
    assert isinstance(make_engine(cfg), PrintEngine)
    assert make_engine(VoiceConfig("print", "", 190, 1.0)).name == "print"


# --------------------------------------------------------------------------- speaker thread


class FakeEngine:
    name = "fake"

    def __init__(self, block: bool = False) -> None:
        self.spoken: list[str] = []
        self.stops = 0
        self._block = block
        self._release = threading.Event()

    def speak(self, text: str) -> None:
        self.spoken.append(text)
        if self._block:
            self._release.wait(2.0)
            self._release.clear()

    def stop(self) -> None:
        self.stops += 1
        self._release.set()


def test_speaker_says_cues_in_the_background() -> None:
    engine = FakeEngine()
    speaker = Speaker(engine, max_delay_s=1.0)
    try:
        speaker.say(cue(CueKind.START, "push-ups"))
        speaker.say(cue(CueKind.SUMMARY, "set done"))
        assert wait_for(lambda: len(engine.spoken) == 2)
        assert set(engine.spoken) == {"push-ups", "set done"}
    finally:
        speaker.close()


@pytest.mark.parametrize("kind", [CueKind.REP, CueKind.READY])
def test_rep_count_and_go_interrupt_a_longer_cue(kind: CueKind) -> None:
    engine = FakeEngine(block=True)
    speaker = Speaker(engine, max_delay_s=1.0)
    try:
        speaker.say(cue(CueKind.START, "a long announcement"))
        assert wait_for(lambda: engine.spoken == ["a long announcement"])
        speaker.say(cue(kind, "now"))
        assert wait_for(lambda: engine.spoken == ["a long announcement", "now"])
        assert engine.stops >= 1
    finally:
        speaker.close()


def test_muted_speaker_says_nothing() -> None:
    engine = FakeEngine()
    speaker = Speaker(engine, max_delay_s=1.0)
    try:
        speaker.set_muted(True)
        speaker.say(cue(CueKind.REP, "1."))
        time.sleep(0.05)
        assert engine.spoken == []
        speaker.set_muted(False)
        speaker.say(cue(CueKind.REP, "2."))
        assert wait_for(lambda: engine.spoken == ["2."])
    finally:
        speaker.close()


# --------------------------------------------------------------------------- cameras


class FakeCapture:
    def __init__(self, index: int) -> None:
        self.index = index
        self.released = False

    def isOpened(self) -> bool:  # noqa: N802 - OpenCV's name
        return self.index in (0, 2)

    def read(self) -> tuple[bool, object]:
        import numpy as np

        return True, np.zeros((720 if self.index == 0 else 1080, 1280, 3), np.uint8)

    def release(self) -> None:
        self.released = True


def test_list_cameras() -> None:
    opened: list[FakeCapture] = []

    def open_camera(i: int) -> FakeCapture:
        opened.append(FakeCapture(i))
        return opened[-1]

    assert list_cameras(4, open_camera) == [(0, 1280, 720), (2, 1280, 1080)]
    assert len(opened) == 4 and all(c.released for c in opened)
