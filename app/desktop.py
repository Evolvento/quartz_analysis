from __future__ import annotations

import os
import socket
import threading
import webbrowser
from pathlib import Path


def _configure_environment() -> Path:
    default_storage = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "GrainAnalysis"
    storage = Path(os.environ.get("STORAGE_DIR", default_storage)).expanduser().resolve()
    storage.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("APP_DESKTOP", "1")
    os.environ["STORAGE_DIR"] = str(storage)
    os.environ.setdefault("DATABASE_URL", f"sqlite:///{(storage / 'grain_analysis.sqlite3').as_posix()}")
    os.environ.setdefault("ECPN_RUNTIME", "onnx")
    os.environ.setdefault("ECPN_DEVICE", "cpu")
    return storage


def _free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def main() -> None:
    storage = _configure_environment()
    from backend.app.main import app
    import uvicorn

    configured_port = os.environ.get("GRAIN_ANALYSIS_PORT", "").strip()
    port = int(configured_port) if configured_port else _free_local_port()
    url = f"http://127.0.0.1:{port}"
    print("Grain Analysis запущен.")
    print(f"Интерфейс: {url}")
    print(f"Данные: {storage}")
    print("Для завершения закройте это окно или нажмите Ctrl+C.")
    no_browser = os.environ.get("GRAIN_ANALYSIS_NO_BROWSER", "0").strip().lower() in {"1", "true", "yes"}
    if not no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning", access_log=False)


if __name__ == "__main__":
    main()
