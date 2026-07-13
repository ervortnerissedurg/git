# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path

from PyInstaller.utils.hooks import (
    collect_dynamic_libs,
    collect_submodules,
)


root = Path.cwd()


def existing_data(source: str, dest: str):
    path = root / source
    if path.exists():
        return [(str(path), dest)]
    return []


datas = []
datas += existing_data("frontend/dist", "frontend/dist")
datas += existing_data("static", "static")
datas += existing_data("data/config.yaml", "data")
datas += existing_data("data/models/bge-small-zh-v1.5-onnx", "data/models/bge-small-zh-v1.5-onnx")

binaries = []
binaries += collect_dynamic_libs("tokenizers")

hiddenimports = []
hiddenimports += collect_submodules("tokenizers")
hiddenimports += [
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
]


a = Analysis(
    ["server.py"],
    pathex=[str(root)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["torch", "sentence_transformers", "transformers", "onnxruntime", "sklearn"],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="INKSTONE",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(root / "assets" / "INKSTONE.ico") if (root / "assets" / "INKSTONE.ico").exists() else None,
)
