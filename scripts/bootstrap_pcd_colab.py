"""Colab bootstrap script for PCD v0.2 DEV-only execution."""

from pathlib import Path
import subprocess

root = Path("/content/pcd")
root.mkdir(parents=True, exist_ok=True)
subprocess.run(["tar", "xzf", "/content/pcd.tgz", "-C", str(root)], check=True)
res = subprocess.run(
    ["bash", "scripts/overnight_pcd.sh", "start"],
    cwd=str(root),
    check=True,
)
pid_file = root / "results" / "pcd_overnight" / "pid"
if not pid_file.exists():
    raise RuntimeError(f"PCD worker PID file missing after startup: {pid_file}")
print(f"PCD Colab bootstrap started in {root} (pid={pid_file.read_text().strip()}, rc={res.returncode})")
