import { describe, expect, it } from "vitest";
import type { Cue } from "./protocol";
import { CueQueue, pickVoice, Speaker, type Voice } from "./speech";

function cue(kind: string, text: string, priority: number, extra: Partial<Cue> = {}): Cue {
  return { kind, text, priority, interrupts: false, urgent: false, ...extra };
}
const rep = (text: string) => cue("rep", text, 5, { interrupts: true, urgent: true });
const live = (text: string) => cue("live", text, 4, { urgent: true });
const setup = (text: string) => cue("setup", text, 1);

class FakeVoice implements Voice {
  said: string[] = [];
  stopped: string[] = [];
  private done: (() => void) | null = null;
  private text = "";

  speak(text: string, done: () => void): void {
    this.said.push(text);
    this.text = text;
    this.done = done;
  }
  stop(): void {
    if (this.done) this.stopped.push(this.text);
    this.finish();
  }
  finish(): void {
    const done = this.done;
    this.done = null;
    done?.();
  }
}

function speaker(): { voice: FakeVoice; speaker: Speaker; wait: (s: number) => void } {
  const voice = new FakeVoice();
  let now = 0;
  return { voice, speaker: new Speaker(voice, 1.5, () => now), wait: (s) => (now += s) };
}

describe("CueQueue", () => {
  it("gives the most important cue first, then the oldest", () => {
    const queue = new CueQueue(1.5);
    [setup("a"), cue("ready", "b", 3), cue("summary", "c", 3)].forEach((c) => queue.push(c, 0));
    expect([queue.pop(1), queue.pop(1), queue.pop(1), queue.pop(1)].map((c) => c?.text)).toEqual([
      "b",
      "c",
      "a",
      undefined,
    ]);
  });

  it("drops late cues, urgent ones sooner, and keeps only the newest setup help", () => {
    const queue = new CueQueue(1.5);
    queue.push(live("hips up"), 0);
    queue.push(setup("step back"), 0);
    queue.push(setup("turn sideways"), 0);
    expect(queue.pop(2)?.text).toBe("turn sideways");
    expect(queue.pop(2)).toBeNull();
  });
});

describe("Speaker", () => {
  it("says one cue at a time", () => {
    const s = speaker();
    s.speaker.say(cue("start", "Push-ups.", 2));
    s.speaker.say(setup("Step back"));
    expect(s.voice.said).toEqual(["Push-ups."]);
    s.voice.finish();
    expect(s.voice.said).toEqual(["Push-ups.", "Step back"]);
  });

  it("lets a rep count cut off everything else, and a newer count the older one", () => {
    const s = speaker();
    s.speaker.say(cue("summary", "Set done.", 3));
    s.speaker.say(rep("1."));
    s.speaker.say(rep("2."));
    expect(s.voice.said).toEqual(["Set done.", "1.", "2."]);
    expect(s.voice.stopped).toEqual(["Set done.", "1."]);
  });

  it("says Go at once instead of finishing the setup talk, but never over a rep count", () => {
    const go = cue("ready", "Ready. Go!", 3, { interrupts: true });
    const s = speaker();
    s.speaker.say(cue("start", "Push-ups. Side-on to the camera.", 2));
    s.speaker.say(setup("Step back"));
    s.speaker.say(go);
    expect(s.voice.said).toEqual(["Push-ups. Side-on to the camera.", "Ready. Go!"]);
    s.speaker.say(rep("1."));
    s.speaker.say(go);
    expect(s.voice.said.at(-1)).toBe("1.");
  });

  it("skips a correction that comes too late", () => {
    const s = speaker();
    s.speaker.say(rep("1. Go lower"));
    s.speaker.say(live("Hips up"));
    s.wait(2);
    s.voice.finish();
    expect(s.voice.said).toEqual(["1. Go lower"]);
  });

  it("is silent while muted and talks again afterwards", () => {
    const s = speaker();
    s.speaker.say(setup("Step back"));
    s.speaker.muted = true;
    s.speaker.say(rep("1."));
    expect(s.voice.stopped).toEqual(["Step back"]);
    s.speaker.muted = false;
    s.speaker.say(rep("2."));
    expect(s.voice.said).toEqual(["Step back", "2."]);
  });
});

describe("pickVoice", () => {
  const voice = (name: string, lang: string, localService = true) =>
    ({ name, lang, localService }) as SpeechSynthesisVoice;

  it("prefers the configured voice, then this computer's English", () => {
    const voices = [
      voice("Thomas", "fr-FR"),
      voice("Google US English", "en-US", false),
      voice("Daniel", "en-GB"),
      voice("Samantha", "en-US"),
    ];
    expect(pickVoice(voices, "Daniel")?.name).toBe("Daniel");
    expect(pickVoice(voices, "Nobody")?.name).toBe("Samantha");
    expect(pickVoice(voices.slice(0, 2), "")?.name).toBe("Google US English");
    expect(pickVoice(voices.slice(0, 1), "Samantha")).toBeNull();
  });
});
