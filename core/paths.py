"""Runtime path helpers for source and PyInstaller builds."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def app_dir() -> Path:
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


def bundle_dir() -> Path:
    if is_frozen() and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS).resolve()
    return app_dir()


def resource_path(*parts: str) -> Path:
    return bundle_dir().joinpath(*parts)


def user_data_dir() -> Path:
    return app_dir() / "data"


def user_data_path(*parts: str) -> Path:
    return user_data_dir().joinpath(*parts)


def bundled_data_path(*parts: str) -> Path:
    return resource_path("data", *parts)


def seed_user_data_file(filename: str) -> Path:
    target = user_data_path(filename)
    if not target.exists():
        source = bundled_data_path(filename)
        if source.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
    return target
