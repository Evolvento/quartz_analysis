from __future__ import annotations

import argparse
import json
import mimetypes
import queue
import sys
import threading
import time
import uuid
from pathlib import Path
from urllib import error, request


IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
PIPELINE = ("complete", "prune", "prune", "prune", "prune", "prune", "prune", "prune", "prune", "prune", "prune", "remove_cracks", "calculate")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Batch process a folder through the FastAPI app and fill the database."
    )
    parser.add_argument("--api", default="http://127.0.0.1:8000", help="Backend URL")
    parser.add_argument("--folder", default="test/Maria", help="Folder with images")
    parser.add_argument("--deposit", default="Месторождение №2", help="Deposit name")
    parser.add_argument("--min-grain-size", type=float, default=50.0, help="Minimum grain size, um")
    parser.add_argument("--line-px", type=float, default=300.0, help="Calibration line length in pixels")
    parser.add_argument("--line-um", type=float, default=100.0, help="Calibration line length in microns")
    parser.add_argument("--limit", type=int, default=0, help="Process only first N images")
    parser.add_argument("--stop-on-error", action="store_true", help="Stop after first failed image")
    args = parser.parse_args()

    api_url = args.api.rstrip("/")
    folder = Path(args.folder)
    images = sorted(path for path in folder.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)
    if args.limit > 0:
        images = images[: args.limit]

    if not images:
        print(f"No images found in {folder}", file=sys.stderr)
        return 1

    print(f"Backend: {api_url}")
    print(f"Folder: {folder.resolve()}")
    print(f"Images: {len(images)}")
    print(f"Deposit: {args.deposit}")
    print(f"Calibration: {args.line_px:g}px = {args.line_um:g}um")
    print(f"Min grain size: {args.min_grain_size:g}um")
    print()

    try:
        health = get_json(f"{api_url}/health", timeout=10)
        print(f"Health: ok={health.get('ok')}")
    except Exception as exc:
        print(f"Backend is not available: {exc}", file=sys.stderr)
        print("Start it first, for example: docker compose up -d db backend", file=sys.stderr)
        return 1

    started = time.time()
    ok_count = 0
    failed: list[tuple[Path, str]] = []

    for index, image_path in enumerate(images, start=1):
        print_progress(index - 1, len(images), prefix="Total")
        print(f"\n[{index}/{len(images)}] {image_path.name}")
        image_started = time.time()

        try:
            result = process_image(api_url, image_path, args)
            print_step("ECPN", result, image_started)

            for step in PIPELINE:
                step_started = time.time()
                result = pipeline_step(api_url, result, step, args)
                print_step(step, result, step_started)

            grains = result.get("grain_summary", {}).get("grains", 0)
            mean_um = result.get("metrics", {}).get("mean_um", 0.0)
            print(f"  done: grains={grains}, mean={mean_um:.2f}um, run_id={result.get('id')}")
            ok_count += 1
        except KeyboardInterrupt:
            print("\nStopped by user. The backend may still finish the current request.")
            return 130
        except Exception as exc:
            message = str(exc)
            failed.append((image_path, message))
            print(f"  ERROR: {message}", file=sys.stderr)
            if args.stop_on_error:
                break
        finally:
            print(f"  image time: {time.time() - image_started:.1f}s")

    print_progress(ok_count + len(failed), len(images), prefix="Total")
    print()
    print(f"Finished in {time.time() - started:.1f}s")
    print(f"Success: {ok_count}")
    print(f"Failed: {len(failed)}")
    if failed:
        print("\nFailed files:")
        for path, message in failed:
            print(f"- {path.name}: {message}")
        return 2

    return 0


def process_image(api_url: str, image_path: Path, args: argparse.Namespace) -> dict:
    calibration = {
        "mode": "single",
        "depositName": args.deposit,
        "line": {"x1": 0, "y1": 0, "x2": args.line_px, "y2": 0},
        "microns": args.line_um,
        "minGrainSizeUm": args.min_grain_size,
    }
    return post_multipart(
        f"{api_url}/process",
        fields={"calibration": json.dumps(calibration, ensure_ascii=False)},
        files={"image": image_path},
        timeout=600,
        label="ECPN",
    )


def pipeline_step(api_url: str, result: dict, operation: str, args: argparse.Namespace) -> dict:
    payload = {
        "id": result["id"],
        "operation": operation,
        "currentMaskUrl": result["mask_url"],
        "micronsPerPixel": result["metrics"]["microns_per_pixel"],
        "minGrainSizeUm": args.min_grain_size,
        "completionOptions": {
            "directionalLength": 19,
            "endpointBridgeDistance": 45,
            "softCloseMaxSize": 25,
            "thicknessPx": 2,
        },
        "crackOptions": {
            "colorThreshold": 5,
            "majority": 0.90,
        },
        "pruneOptions": {
            "maxBranchLength": 10000,
            "thicknessPx": 2,
        },
    }
    data = post_json(f"{api_url}/pipeline-step", payload, timeout=600, label=operation)
    merged = {
        **result,
        **data,
        "segmentation_source": result.get("segmentation_source") or data.get("segmentation_source"),
        "alignment": {**(result.get("alignment") or {}), **(data.get("alignment") or {})},
    }
    return merged


def get_json(url: str, timeout: int) -> dict:
    with request.urlopen(url, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def post_json(url: str, payload: dict, timeout: int, label: str = "request") -> dict:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    return run_with_spinner(label, lambda: open_json(req, timeout))


def post_multipart(
    url: str,
    fields: dict[str, str],
    files: dict[str, Path],
    timeout: int,
    label: str = "request",
) -> dict:
    boundary = f"----grainbatch-{uuid.uuid4().hex}"
    chunks: list[bytes] = []

    for name, value in fields.items():
        chunks.extend(
            [
                f"--{boundary}\r\n".encode("utf-8"),
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8"),
                value.encode("utf-8"),
                b"\r\n",
            ]
        )

    for name, path in files.items():
        mime_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        chunks.extend(
            [
                f"--{boundary}\r\n".encode("utf-8"),
                (
                    f'Content-Disposition: form-data; name="{name}"; filename="{path.name}"\r\n'
                    f"Content-Type: {mime_type}\r\n\r\n"
                ).encode("utf-8"),
                path.read_bytes(),
                b"\r\n",
            ]
        )

    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(chunks)
    req = request.Request(
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    return run_with_spinner(label, lambda: open_json(req, timeout))


def open_json(req: request.Request, timeout: int) -> dict:
    try:
        with request.urlopen(req, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc


def run_with_spinner(label: str, func):
    result_queue: queue.Queue = queue.Queue(maxsize=1)

    def worker() -> None:
        try:
            result_queue.put(("ok", func()))
        except BaseException as exc:
            result_queue.put(("error", exc))

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    started = time.time()
    frames = "|/-\\"
    frame_index = 0

    while thread.is_alive():
        elapsed = time.time() - started
        frame = frames[frame_index % len(frames)]
        print(f"\r  {label:<14} running {elapsed:6.1f}s {frame}", end="", flush=True)
        frame_index += 1
        try:
            thread.join(0.5)
        except KeyboardInterrupt:
            print(f"\r  {label:<14} interrupted after {elapsed:6.1f}s")
            raise

    status, value = result_queue.get()
    elapsed = time.time() - started
    print(f"\r  {label:<14} response {elapsed:6.1f}s     ")
    if status == "error":
        raise value
    return value


def print_step(name: str, result: dict, started: float) -> None:
    mask_url = result.get("mask_url", "")
    grains = result.get("grain_summary", {}).get("grains", 0)
    print(f"  {name:<14} {time.time() - started:6.1f}s  grains={grains}  mask={Path(mask_url).name}")


def print_progress(done: int, total: int, prefix: str = "") -> None:
    width = 28
    ratio = 0.0 if total == 0 else min(1.0, done / total)
    filled = int(width * ratio)
    bar = "#" * filled + "-" * (width - filled)
    print(f"\r{prefix}: [{bar}] {done}/{total}", end="", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
