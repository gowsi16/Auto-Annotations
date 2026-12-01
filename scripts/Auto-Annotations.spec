# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller specification for AUTO-ANNOTATIONS (--onedir Windows desktop bundle)."""

from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

ROOT = Path(SPECPATH).resolve().parent

datas = [
    (str(ROOT / "configs" / "default_settings.json"), "configs"),
    (str(ROOT / "app" / "database" / "migrations" / "*.sql"), "app/database/migrations"),
]
datas += collect_data_files("ultralytics")
binaries = collect_dynamic_libs("onnxruntime")

hiddenimports = [
    "PySide6.QtSvg",
    "PySide6.QtXml",
    "onnxruntime",
    "ultralytics",
    "yaml",
    "psutil",
    "PIL",
    "cv2",
]

a = Analysis(
    [str(ROOT / "main.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "IPython", "jupyter"],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Auto-Annotations",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="Auto-Annotations",
)
