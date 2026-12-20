// One set: sends camera pictures to the server and hands its answers to the page.

import type { ExerciseName, FrameMessage, ServerMessage, Settings, Summary } from "./protocol";

export interface LiveHandlers {
  onFrame: (frame: FrameMessage) => void;
  onSummary: (summary: Summary) => void;
  onProblem: (message: string) => void;
}

const TIME_BYTES = 8;

/** Size of the picture to send: the longest side is at most `maxSide`. */
export function sendSize(width: number, height: number, maxSide: number): [number, number] {
  const scale = Math.min(1, maxSide / Math.max(width, height));
  return [Math.round(width * scale), Math.round(height * scale)];
}

/** A picture message: the page's clock in seconds (8 bytes, little-endian), then the JPEG. */
export function packFrame(seconds: number, jpeg: ArrayBuffer): Uint8Array<ArrayBuffer> {
  const message = new Uint8Array(TIME_BYTES + jpeg.byteLength);
  new DataView(message.buffer).setFloat64(0, seconds, true);
  message.set(new Uint8Array(jpeg), TIME_BYTES);
  return message;
}

export function liveUrl(location: { protocol: string; host: string }): string {
  return `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/api/live`;
}

export class LiveSet {
  private readonly socket: WebSocket;
  private readonly canvas = document.createElement("canvas");
  private readonly context: CanvasRenderingContext2D;
  private inFlight = 0;
  private lastPicture = -1;
  private paused = false;
  private over = false; // a summary, a problem or close() ends the set

  constructor(
    private readonly video: HTMLVideoElement,
    private readonly frames: Settings["frames"],
    exercise: ExerciseName,
    goal: number | null,
    private readonly handlers: LiveHandlers,
  ) {
    const context = this.canvas.getContext("2d", { alpha: false, willReadFrequently: true });
    if (context === null) throw new Error("this browser cannot draw pictures");
    this.context = context;
    this.socket = new WebSocket(liveUrl(window.location));
    this.socket.onopen = () => {
      this.command({ type: "start", exercise, goal });
      this.waitForPicture();
    };
    this.socket.onmessage = (event: MessageEvent<string>) =>
      this.receive(JSON.parse(event.data) as ServerMessage);
    this.socket.onclose = () =>
      this.fail("The connection to FormGuard was lost. Is it still running in the Terminal?");
  }

  setPaused(paused: boolean): void {
    if (paused === this.paused) return;
    this.paused = paused;
    if (!paused) this.command({ type: "resume" });
  }

  /** Ask for the summary; it arrives through `onSummary`. */
  finish(): void {
    this.paused = true;
    this.command({ type: "finish" });
  }

  close(): void {
    this.over = true;
    this.socket.close();
  }

  private command(command: object): void {
    if (this.socket.readyState === WebSocket.OPEN) this.socket.send(JSON.stringify(command));
  }

  private receive(message: ServerMessage): void {
    if (this.over) return;
    if (message.type === "frame") {
      this.inFlight -= 1;
      this.handlers.onFrame(message);
    } else if (message.type === "summary") {
      this.close();
      this.handlers.onSummary(message);
    } else {
      this.fail(message.message);
    }
  }

  private fail(message: string): void {
    if (this.over) return;
    this.close();
    this.handlers.onProblem(message);
  }

  /** Runs once per new camera picture. */
  private waitForPicture(): void {
    if (this.over) return;
    const next = () => {
      this.waitForPicture();
      void this.sendPicture();
    };
    if ("requestVideoFrameCallback" in this.video) this.video.requestVideoFrameCallback(next);
    else requestAnimationFrame(next);
  }

  private async sendPicture(): Promise<void> {
    const { video, frames } = this;
    if (this.over || this.paused || this.inFlight >= frames.inFlight) return;
    if (video.videoWidth === 0 || video.currentTime === this.lastPicture) return;
    this.lastPicture = video.currentTime;
    this.inFlight += 1;
    const seconds = performance.now() / 1000;
    const [width, height] = sendSize(video.videoWidth, video.videoHeight, frames.maxSide);
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
    }
    this.context.drawImage(video, 0, 0, width, height);
    const blob = await new Promise<Blob | null>((resolve) =>
      this.canvas.toBlob(resolve, "image/jpeg", frames.jpegQuality),
    );
    if (blob === null || this.over || this.paused || this.socket.readyState !== WebSocket.OPEN) {
      this.inFlight -= 1;
      return;
    }
    const jpeg = await blob.arrayBuffer();
    this.socket.send(packFrame(seconds, jpeg));
  }
}
