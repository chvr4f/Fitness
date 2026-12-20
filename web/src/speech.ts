// The coach's voice, with the browser's own speech (no internet needed for the Mac's voices).
// Same rules as src/formguard/speech.py: one cue at a time, the most important first, a rep count
// cuts off whatever is being said, and a cue that comes too late is dropped.

import type { Cue, VoiceSettings } from "./protocol";

/** Cues that stay useful for a while (setup help, summary) may wait this much longer. */
const RELAXED_DELAY_FACTOR = 4;
/** The speed browsers call 1.0, in words per minute. */
const NORMAL_WORDS_PER_MINUTE = 175;

export class CueQueue {
  private items: { deadline: number; cue: Cue }[] = [];

  constructor(private readonly maxDelay: number) {}

  get size(): number {
    return this.items.length;
  }

  clear(): void {
    this.items = [];
  }

  push(cue: Cue, now: number): void {
    if (cue.interrupts) this.items = this.items.filter((x) => x.cue.priority > cue.priority);
    if (cue.kind === "setup") this.items = this.items.filter((x) => x.cue.kind !== "setup");
    const delay = this.maxDelay * (cue.urgent ? 1 : RELAXED_DELAY_FACTOR);
    this.items.push({ deadline: now + delay, cue });
  }

  /** The most important cue that is not too late, the oldest first among equals. */
  pop(now: number): Cue | null {
    this.items = this.items.filter((x) => x.deadline >= now);
    let best: { deadline: number; cue: Cue } | null = null;
    for (const item of this.items) {
      if (best === null || item.cue.priority > best.cue.priority) best = item;
    }
    if (best === null) return null;
    this.items = this.items.filter((x) => x !== best);
    return best.cue;
  }
}

export interface Voice {
  /** Say a text; `done` is called once, when it ends, fails or is stopped. */
  speak(text: string, done: () => void): void;
  stop(): void;
}

export class BrowserVoice implements Voice {
  private current: SpeechSynthesisUtterance | null = null; // kept: Chrome forgets unreferenced ones

  constructor(private readonly settings: VoiceSettings) {
    // Browsers load their voices on the first request, too late for the first sentence.
    if ("speechSynthesis" in window) window.speechSynthesis.getVoices();
  }

  speak(text: string, done: () => void): void {
    if (!("speechSynthesis" in window)) {
      done();
      return;
    }
    const utterance = new SpeechSynthesisUtterance(text);
    const voice = pickVoice(window.speechSynthesis.getVoices(), this.settings.name);
    if (voice) utterance.voice = voice;
    utterance.lang = voice?.lang ?? "en-US";
    utterance.rate = this.settings.wordsPerMinute / NORMAL_WORDS_PER_MINUTE;
    // Some browsers never report the end of a text: do not let that silence the coach.
    const limit = window.setTimeout(() => finish(), 2000 + text.length * 120);
    const finish = () => {
      if (this.current !== utterance) return;
      window.clearTimeout(limit);
      this.current = null;
      done();
    };
    utterance.onend = finish;
    utterance.onerror = finish;
    this.current = utterance;
    window.speechSynthesis.speak(utterance);
  }

  stop(): void {
    const utterance = this.current;
    if (!("speechSynthesis" in window) || utterance === null) return;
    window.speechSynthesis.cancel();
    utterance.onend?.call(utterance, new Event("end") as SpeechSynthesisEvent);
  }
}

/** The configured voice, else an English one of this computer, else any English one. */
export function pickVoice(
  voices: SpeechSynthesisVoice[],
  name: string,
): SpeechSynthesisVoice | null {
  const english = voices.filter((v) => v.lang.replace("_", "-").startsWith("en"));
  return (
    english.find((v) => v.name === name) ??
    english.find((v) => name !== "" && v.name.startsWith(name)) ??
    english.find((v) => v.localService && v.lang.replace("_", "-") === "en-US") ??
    english.find((v) => v.localService) ??
    english[0] ??
    null
  );
}

export class Speaker {
  private readonly queue: CueQueue;
  private current: Cue | null = null;
  private isMuted = false;

  constructor(
    private readonly voice: Voice,
    maxDelaySeconds: number,
    private readonly clock: () => number = () => performance.now() / 1000,
  ) {
    this.queue = new CueQueue(maxDelaySeconds);
  }

  get muted(): boolean {
    return this.isMuted;
  }

  set muted(muted: boolean) {
    this.isMuted = muted;
    if (muted) this.silence();
  }

  say(cue: Cue): void {
    if (this.isMuted) return;
    this.queue.push(cue, this.clock());
    if (this.current === null) this.next();
    else if (cue.interrupts && this.current.priority <= cue.priority) this.voice.stop();
  }

  /** Stop talking and forget what was still to be said. */
  silence(): void {
    this.queue.clear();
    this.voice.stop();
  }

  private next(): void {
    const cue = this.queue.pop(this.clock());
    this.current = cue;
    if (cue === null) return;
    this.voice.speak(cue.text, () => {
      this.current = null;
      this.next();
    });
  }
}
