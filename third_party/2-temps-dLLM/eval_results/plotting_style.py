"""Shared matplotlib style for the pass@k plots.

Trimmed from the ``local-plot`` branch of RL-dLLM-snellius, keeping only the
rcParams that define the figure style used by ``plots.ipynb``. ``usetex`` is
enabled automatically when a LaTeX toolchain (``latex`` + ``dvipng``) is
available and falls back to mathtext otherwise, so the notebook still renders
in environments without LaTeX (e.g. the ``rl-dllm`` conda env).
"""

import shutil

import matplotlib

text_width = 5.50107  # in --> matches the paper template column width
dpi = 300

fs_m1 = 6  # figure ticks
fs = 8  # regular figure text
fs_p1 = 9  # figure titles

matplotlib.rc("font", size=fs)  # controls default text sizes
matplotlib.rc("axes", titlesize=fs)  # fontsize of the axes title
matplotlib.rc("axes", labelsize=fs)  # fontsize of the x and y labels
matplotlib.rc("xtick", labelsize=fs_m1)  # fontsize of the tick labels
matplotlib.rc("ytick", labelsize=fs_m1)  # fontsize of the tick labels
matplotlib.rc("legend", fontsize=fs_m1)  # legend fontsize
matplotlib.rc(
    "figure", titlesize=fs_p1, dpi=dpi, autolayout=True
)  # fontsize of the figure
matplotlib.rc("lines", linewidth=1, markersize=3)
matplotlib.rc("savefig", dpi=1200, bbox="tight")
matplotlib.rc("grid", alpha=0.3)
matplotlib.rc("axes", grid=True)

matplotlib.rc("font", **{"family": "serif", "serif": ["Palatino"]})

# Use LaTeX only when it is installed; otherwise fall back to mathtext so the
# notebook still renders. Notebook label strings pick `%` vs `\%` via USE_TEX.
USE_TEX = shutil.which("latex") is not None and shutil.which("dvipng") is not None
matplotlib.rc("text", usetex=USE_TEX)
