// Opening a camera and remembering the choice.

export interface CameraOption {
  id: string;
  label: string;
}

const CAMERA_KEY = "formguard.camera";
const mirrorKey = (id: string) => `formguard.mirror.${id}`;

export function savedCamera(): string | null {
  return localStorage.getItem(CAMERA_KEY);
}

export function saveCamera(id: string): void {
  localStorage.setItem(CAMERA_KEY, id);
}

/** A laptop camera acts like a mirror; a phone filming from the side should not. */
export function savedMirror(id: string, label: string, byDefault: boolean): boolean {
  const saved = localStorage.getItem(mirrorKey(id));
  if (saved !== null) return saved === "yes";
  return byDefault && !/iphone|ipad|back|rear/i.test(label);
}

export function saveMirror(id: string, mirror: boolean): void {
  localStorage.setItem(mirrorKey(id), mirror ? "yes" : "no");
}

/** Cameras of this computer. Their names are only known once a camera has been allowed. */
export async function listCameras(): Promise<CameraOption[]> {
  const devices = await navigator.mediaDevices.enumerateDevices();
  return devices
    .filter((d) => d.kind === "videoinput" && d.deviceId !== "")
    .map((d, i) => ({ id: d.deviceId, label: d.label || `Camera ${i + 1}` }));
}

/** Open the wanted camera, or any other one if it is not connected any more. No sound. */
export async function openCamera(
  id: string | null,
  size: { width: number; height: number },
): Promise<MediaStream> {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new DOMException("no camera access on this address", "SecurityError");
  }
  const picture = {
    width: { ideal: size.width },
    height: { ideal: size.height },
    frameRate: { ideal: 30 },
  };
  const open = (video: MediaTrackConstraints) =>
    navigator.mediaDevices.getUserMedia({ video, audio: false });
  if (id === null) return open(picture);
  try {
    return await open({ ...picture, deviceId: { exact: id } });
  } catch (error) {
    const gone = error instanceof DOMException && /Overconstrained|NotFound/.test(error.name);
    if (gone) return open(picture);
    throw error;
  }
}

export function explainCameraError(error: unknown): string {
  switch (error instanceof DOMException ? error.name : "") {
    case "NotAllowedError":
      return (
        "The browser is not allowed to use the camera. Click the camera icon next to the address " +
        "and allow it. On a Mac, also check System Settings, Privacy & Security, Camera."
      );
    case "NotFoundError":
      return "No camera was found. Connect one, then try again.";
    case "NotReadableError":
    case "AbortError":
      return "The camera is busy. Close other programs that use it, then try again.";
    case "SecurityError":
      return "Browsers only open the camera on this computer's own address: use http://localhost.";
    default:
      return "The camera could not be opened. Try again, or choose another camera.";
  }
}
