"""Evidence shared by performance reports; nothing runs in the simulation loop."""

import csv
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import io
import json
import os
from pathlib import Path
import platform
import subprocess


def lower_own_priority():
    """Only this benchmark process; existing workers are never changed."""
    if os.name != "nt":
        return False
    import ctypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    return bool(kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def command_output(arguments):
    try:
        result = subprocess.run(
            arguments,
            capture_output=True,
            text=True,
            timeout=15,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        return result.stdout.strip() if result.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def machine_report():
    report = {
        "system": platform.system(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "python": platform.python_version(),
    }
    if os.name == "nt":
        script = """$cpu=Get-CimInstance Win32_Processor
$os=Get-CimInstance Win32_OperatingSystem
$load=Get-CimInstance Win32_PerfFormattedData_PerfOS_Processor -Filter "Name='_Total'"
@{cpu_name=$cpu.Name;physical_cores=$cpu.NumberOfCores;logical_processors=$cpu.NumberOfLogicalProcessors;usable_ram_bytes=(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory;os_name=$os.Caption;os_build=$os.BuildNumber;cpu_utilization_percent_at_probe=$load.PercentProcessorTime}|ConvertTo-Json -Compress
"""
        raw = command_output(["powershell", "-NoProfile", "-Command", script])
        if raw:
            try:
                report.update(json.loads(raw))
            except (ValueError, TypeError):
                report["hardware_probe"] = "PowerShell returned unreadable metadata"
        power_scheme = command_output(["powercfg.exe", "/getactivescheme"])
        if power_scheme:
            report["windows_power_scheme"] = power_scheme
    gpu = command_output(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,utilization.gpu,temperature.gpu",
            "--format=csv,noheader,nounits",
        ]
    )
    if gpu:
        report["nvidia_gpus"] = [
            dict(
                zip(
                    (
                        "name", "driver", "memory_mib", "utilization_percent_at_probe",
                        "temperature_c_at_probe",
                    ),
                    (value.strip() for value in row),
                )
            )
            for row in csv.reader(io.StringIO(gpu))
        ]
    return report


def provenance(root):
    root = Path(root)
    files = [root / name for name in ("Cargo.toml", "Cargo.lock", "build.rs")]
    files += sorted((root / "src").rglob("*.rs"))
    versions = {}
    for name in ("numpy", "gymnasium", "torch", "Pillow"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_revision_at_measurement": command_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"]
        ),
        "source_worktree_dirty": bool(
            command_output(["git", "-C", str(root), "status", "--porcelain"])
        ),
        "rust_source_sha256": {
            p.relative_to(root).as_posix(): digest(p) for p in files if p.is_file()
        },
        "packages": versions,
        "identity_notice": "Source snapshot and artifact hashes are recorded separately; this is not an embedded binary/source attestation.",
    }
