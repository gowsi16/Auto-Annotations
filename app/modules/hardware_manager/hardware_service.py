"""CPU, RAM, disk space, and optional GPU/accelerator inspection."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import platform
import shutil

import psutil


@dataclass(slots=True)
class HardwareProfile:
    """Snapshot of host compute and memory capabilities."""

    os_name: str
    cpu_name: str
    cpu_cores_logical: int
    total_ram_mb: int
    available_ram_mb: int
    process_rss_mb: float
    cuda_available: bool
    cuda_device_name: str | None
    directml_available: bool
    recommended_device: str


class HardwareManager:
    """Queries CPU, memory, storage, and accelerator availability safely."""

    def probe(self, check_accelerators: bool = True) -> HardwareProfile:
        vm = psutil.virtual_memory()
        proc = psutil.Process(os.getpid())
        rss_mb = proc.memory_info().rss / (1024 * 1024)

        cuda_ok = False
        cuda_name: str | None = None
        dml_ok = False

        if check_accelerators:
            try:
                import torch  # type: ignore

                if torch.cuda.is_available():
                    cuda_ok = True
                    cuda_name = torch.cuda.get_device_name(0)
            except Exception:
                pass

            try:
                import onnxruntime as ort  # type: ignore

                providers = ort.get_available_providers()
                dml_ok = "DmlExecutionProvider" in providers
                if not cuda_ok and "CUDAExecutionProvider" in providers:
                    cuda_ok = True
            except Exception:
                pass

        recommended = "cuda" if cuda_ok else "cpu"

        return HardwareProfile(
            os_name=f"{platform.system()} {platform.release()}",
            cpu_name=platform.processor() or platform.machine() or "CPU",
            cpu_cores_logical=os.cpu_count() or 1,
            total_ram_mb=int(vm.total // (1024 * 1024)),
            available_ram_mb=int(vm.available // (1024 * 1024)),
            process_rss_mb=round(rss_mb, 1),
            cuda_available=cuda_ok,
            cuda_device_name=cuda_name,
            directml_available=dml_ok,
            recommended_device=recommended,
        )

    def free_disk_gb(self, path: Path) -> float:
        """Return free disk space in GB for the volume containing path."""
        target = Path(path)
        while not target.exists() and target.parent != target:
            target = target.parent
        usage = shutil.disk_usage(target)
        return round(usage.free / (1024 ** 3), 2)

    def current_process_ram_mb(self) -> float:
        """Return current Python process RSS in MB."""
        return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)

    def is_memory_pressure_high(self, threshold_available_mb: int = 1024) -> bool:
        """Return True if system available RAM drops below threshold."""
        avail_mb = psutil.virtual_memory().available // (1024 * 1024)
        return avail_mb < threshold_available_mb
