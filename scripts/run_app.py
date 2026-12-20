"""Start the FormGuard web app: one command, then everything happens in the browser.

Examples::

    uv run python scripts/run_app.py                # build the page if needed, open the browser
    uv run python scripts/run_app.py --port 8001    # if port 8000 is already in use
    uv run python scripts/run_app.py --device mps   # run the pose model on an Apple GPU

Stop it with Ctrl+C. The page is served to this computer only. The camera picture goes from the
browser to this program and nowhere else, and is never saved.

To work on the page itself, run ``npm run dev`` in ``web/`` next to
``uv run python scripts/run_app.py --no-browser``.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import shutil
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from collections.abc import Iterator
from pathlib import Path

import uvicorn

from formguard.api.app import HOST, create_app
from formguard.api.config import DEFAULT_WEB_CONFIG_PATH, load_web_config
from formguard.config import DEFAULT_CONFIG_PATH, REPO_ROOT, load_config
from formguard.pose import PoseEstimator

WEB_DIR = REPO_ROOT / "web"
DIST_DIR = WEB_DIR / "dist"
#: What the built page depends on.
SOURCES = ("src", "public", "index.html", "package.json", "package-lock.json", "vite.config.ts")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--port", type=int, help="port of the page (default: configs/web_app.yaml)")
    p.add_argument("--device", help="override the pose model's device (cpu, mps, cuda:0)")
    p.add_argument("--no-browser", action="store_true", help="do not open the browser")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="FormGuard YAML config")
    p.add_argument("--web-config", type=Path, default=DEFAULT_WEB_CONFIG_PATH)
    return p.parse_args()


def source_files() -> Iterator[Path]:
    for name in SOURCES:
        path = WEB_DIR / name
        if path.is_dir():
            yield from (f for f in path.rglob("*") if f.is_file())
        elif path.exists():
            yield path


def build_is_current() -> bool:
    index = DIST_DIR / "index.html"
    if not index.exists():
        return False
    built = index.stat().st_mtime
    return all(f.stat().st_mtime <= built for f in source_files())


def build_page() -> None:
    """Build ``web/dist`` with npm if it is missing or older than its sources."""
    if build_is_current():
        return
    npm = shutil.which("npm")
    if npm is None:
        sys.exit("The page has to be built once with Node.js: install it from https://nodejs.org")
    installed, lock = WEB_DIR / "node_modules" / ".package-lock.json", WEB_DIR / "package-lock.json"
    steps = [[npm, "run", "build"]]
    if not installed.exists() or installed.stat().st_mtime < lock.stat().st_mtime:
        steps.insert(0, [npm, "ci", "--no-audit", "--no-fund"])
    print("Building the page ...")
    for step in steps:
        done = subprocess.run(step, cwd=WEB_DIR, capture_output=True, text=True)
        if done.returncode != 0:
            sys.exit(f"{done.stdout}\n{done.stderr}\nBuilding the page failed (see above).")


def port_is_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex((HOST, port)) != 0


def announce(server: uvicorn.Server, url: str, open_browser: bool) -> None:
    while not server.started:
        if server.should_exit:
            return
        time.sleep(0.05)
    print(f"\nFormGuard is ready: {url}\nStop it with Ctrl+C.")
    if open_browser:
        webbrowser.open(url)


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args()
    cfg = load_config(args.config)
    if args.device:
        cfg = dataclasses.replace(cfg, pose=dataclasses.replace(cfg.pose, device=args.device))
    web = load_web_config(cfg, args.web_config)
    port = args.port or web.port
    if not port_is_free(port):
        sys.exit(f"Port {port} is already in use. Try: --port {port + 1}")
    build_page()

    print(f"Loading the pose model ({cfg.pose.model}, {cfg.pose.device}) ...")
    estimator = PoseEstimator(cfg.pose)
    estimator.warmup(cfg.pose.imgsz * cfg.camera.height // cfg.camera.width, cfg.pose.imgsz)

    app = create_app(cfg, web, estimator, DIST_DIR)
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host=HOST,
            port=port,
            log_level="warning",
            ws_max_size=web.frames.max_bytes,
            timeout_graceful_shutdown=1,
        )
    )
    url = f"http://localhost:{port}"
    threading.Thread(target=announce, args=(server, url, not args.no_browser), daemon=True).start()
    server.run()


if __name__ == "__main__":
    main()
