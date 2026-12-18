"""Text-to-speech for the voice coach, on a background thread so the video never waits.

Engines use the computer's built-in voices (no extra packages, no internet, nothing recorded):

* ``say``      macOS (``say`` command)
* ``windows``  Windows SAPI voices, through PowerShell
* ``espeak``   Linux (``espeak-ng`` or ``espeak``)
* ``print``    no sound, the cue is printed (tests, or a machine without a voice)

``auto`` picks the engine for the current OS and falls back to ``print`` if it is missing.

Speaking policy (:class:`CueQueue`): one cue at a time; a rep count interrupts what is being
said and clears older, less important cues; urgent cues (rep counts, live corrections) not
started within ``max_delay_s`` are dropped, because late feedback is worse than none; only the
newest setup cue is kept.
"""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from typing import Protocol

from formguard.coach import URGENT, Cue, CueKind
from formguard.config import VoiceConfig

log = logging.getLogger(__name__)

#: Non-urgent cues (announcements, setup, summaries) may wait this many times longer.
RELAXED_DELAY_FACTOR = 3.0


class SpeechEngine(Protocol):
    name: str

    def speak(self, text: str) -> None:
        """Say ``text``; blocks until it is finished or :meth:`stop` is called."""

    def stop(self) -> None:
        """Cut off the current utterance (no-op if silent)."""


class PrintEngine:
    """No sound: prints each cue (used for tests and when no voice is available)."""

    name = "print"

    def speak(self, text: str) -> None:
        print(f"[coach] {text}", flush=True)

    def stop(self) -> None:
        pass


class CommandEngine:
    """Speaks by running one external command per utterance (``say``, PowerShell, espeak)."""

    def __init__(self, name: str, command: Callable[[str], list[str]]) -> None:
        self.name = name
        self._command = command
        self._proc: subprocess.Popen[bytes] | None = None
        self._lock = threading.Lock()

    def speak(self, text: str) -> None:
        with self._lock:
            proc = subprocess.Popen(
                self._command(text),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self._proc = proc
        proc.wait()
        with self._lock:
            self._proc = None

    def stop(self) -> None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                self._proc.terminate()


def say_command(text: str, voice: str, rate_wpm: int) -> list[str]:
    """macOS ``say``. The text is one argument (never parsed by a shell)."""
    cmd = ["say", "-r", str(rate_wpm)]
    if voice:
        cmd += ["-v", voice]
    return [*cmd, text.lstrip("-")]


def windows_command(text: str, voice: str, rate_wpm: int) -> list[str]:
    """Windows SAPI through PowerShell. SAPI rates go from -10 to 10 (0 is about 180 wpm)."""

    def quoted(s: str) -> str:
        return "'" + s.replace("'", "''") + "'"

    rate = max(-10, min(10, round((rate_wpm - 180) / 15)))
    script = "Add-Type -AssemblyName System.Speech; "
    script += "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
    if voice:  # an unknown voice name keeps the default voice
        script += f"try {{ $s.SelectVoice({quoted(voice)}) }} catch {{}}; "
    script += f"$s.Rate = {rate}; $s.Speak({quoted(text)})"
    return ["powershell", "-NoProfile", "-NonInteractive", "-Command", script]


def espeak_command(binary: str, text: str, rate_wpm: int) -> list[str]:
    """espeak-ng / espeak with its default English voice (macOS voice names do not apply)."""
    return [binary, "-s", str(rate_wpm), text.lstrip("-")]


_VOICE_LINE = re.compile(r"^(?P<name>.+?)\s+[a-z]{2,3}_[A-Za-z0-9]+\s+#")


def parse_mac_voices(listing: str) -> set[str]:
    """Voice names from ``say -v '?'`` lines like ``Eddy (English (UK)) en_GB    # Hello!``."""
    return {m["name"] for line in listing.splitlines() if (m := _VOICE_LINE.match(line))}


def mac_voices() -> set[str]:
    """Names of the installed macOS voices."""
    try:
        out = subprocess.run(
            ["say", "-v", "?"], capture_output=True, text=True, timeout=5, check=False
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return set()
    return parse_mac_voices(out)


def make_engine(cfg: VoiceConfig) -> SpeechEngine:
    """The configured engine, or :class:`PrintEngine` if it is not available here."""
    engine = cfg.engine
    if engine == "auto":
        engine = {"darwin": "say", "win32": "windows"}.get(sys.platform, "espeak")
    if engine == "say" and shutil.which("say"):
        voice = cfg.voice
        if voice and voice not in mac_voices():
            log.warning("macOS voice %r not installed; using the system default voice", voice)
            voice = ""
        return CommandEngine("say", lambda text: say_command(text, voice, cfg.rate_wpm))
    if engine == "windows" and shutil.which("powershell"):
        return CommandEngine("windows", lambda text: windows_command(text, cfg.voice, cfg.rate_wpm))
    if engine == "espeak":
        binary = shutil.which("espeak-ng") or shutil.which("espeak")
        if binary:
            return CommandEngine("espeak", lambda text: espeak_command(binary, text, cfg.rate_wpm))
    if engine != "print":
        log.warning("speech engine %r is not available; coach cues are printed instead", engine)
    return PrintEngine()


class CueQueue:
    """Pending cues and the policy for which one to say next. Not thread-safe on its own."""

    def __init__(self, max_delay_s: float) -> None:
        self._max_delay_s = max_delay_s
        self._items: list[tuple[float, Cue]] = []  # (deadline, cue), oldest first

    def __len__(self) -> int:
        return len(self._items)

    def clear(self) -> None:
        self._items.clear()

    def push(self, cue: Cue, now: float) -> None:
        if cue.interrupts:
            self._items = [(d, c) for d, c in self._items if c.priority > cue.priority]
        if cue.kind is CueKind.SETUP:
            self._items = [(d, c) for d, c in self._items if c.kind is not CueKind.SETUP]
        factor = 1.0 if cue.kind in URGENT else RELAXED_DELAY_FACTOR
        self._items.append((now + self._max_delay_s * factor, cue))

    def pop(self, now: float) -> Cue | None:
        """The most important cue that is not too late (oldest first among equals)."""
        self._items = [(d, c) for d, c in self._items if d >= now]
        if not self._items:
            return None
        best = max(range(len(self._items)), key=lambda i: (self._items[i][1].priority, -i))
        return self._items.pop(best)[1]


class Speaker:
    """Says cues one at a time on a daemon thread. :meth:`say` never blocks."""

    def __init__(
        self,
        engine: SpeechEngine,
        max_delay_s: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.engine = engine
        self._clock = clock
        self._queue = CueQueue(max_delay_s)
        self._cond = threading.Condition()
        self._current: Cue | None = None
        self._closed = False
        self.muted = False
        self._thread = threading.Thread(target=self._run, name="formguard-speech", daemon=True)
        self._thread.start()

    def say(self, cue: Cue) -> None:
        if self.muted:
            return
        with self._cond:
            current = self._current
            if cue.interrupts and current is not None and current.priority <= cue.priority:
                self.engine.stop()
            self._queue.push(cue, self._clock())
            self._cond.notify()

    def set_muted(self, muted: bool) -> None:
        self.muted = muted
        if muted:
            with self._cond:
                self._queue.clear()
                self.engine.stop()

    def close(self, timeout: float = 2.0) -> None:
        with self._cond:
            self._closed = True
            self._queue.clear()
            self.engine.stop()
            self._cond.notify()
        self._thread.join(timeout)

    def _run(self) -> None:
        while True:
            with self._cond:
                while not self._closed and not self._queue:
                    self._cond.wait()
                if self._closed:
                    return
                cue = self._queue.pop(self._clock())
                self._current = cue
            if cue is not None:
                try:
                    self.engine.speak(cue.text)
                except Exception:  # noqa: BLE001 - speech must never stop the demo
                    log.exception("speech engine %s failed", self.engine.name)
            with self._cond:
                self._current = None
