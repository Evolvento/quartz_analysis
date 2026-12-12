import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_dynamic_libs


project_dir = Path(SPECPATH)
frontend_dist = Path(
    os.environ.get("GRAIN_ANALYSIS_FRONTEND_DIST", project_dir / "frontend" / "dist")
).resolve()
datas = [
    (str(frontend_dist), "frontend_dist"),
    (str(project_dir / "backend" / "samples"), "backend/samples"),
    (str(project_dir / "backend" / "models" / "ecpn" / "MLEEP-single.onnx"), "backend/models/ecpn"),
    (str(project_dir / "backend" / "models" / "ecpn" / "MLEEP-multi.onnx"), "backend/models/ecpn"),
]
single_model_data = project_dir / "backend" / "models" / "ecpn" / "MLEEP-single.onnx.data"
if single_model_data.is_file():
    datas.append((str(single_model_data), "backend/models/ecpn"))
binaries = collect_dynamic_libs("onnxruntime")

a = Analysis(
    [str(project_dir / "desktop.py")],
    pathex=[str(project_dir)],
    binaries=binaries,
    datas=datas,
    hiddenimports=[
        "uvicorn.logging",
        "uvicorn.loops.auto",
        "uvicorn.protocols.http.auto",
        "uvicorn.protocols.websockets.auto",
        "uvicorn.lifespan.on",
    ],
    excludes=[
        "celery", "redis", "psycopg", "torch", "torchvision", "timm",
        "scipy", "skimage", "pandas", "matplotlib", "tkinter",
    ],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="GrainAnalysis",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
