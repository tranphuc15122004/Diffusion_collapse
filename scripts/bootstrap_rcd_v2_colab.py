"""Run via colab exec -f after uploading /content/rcdv2.tgz to a new runtime."""
import pathlib
import subprocess

root = pathlib.Path("/content/rcdv2")
root.mkdir(exist_ok=True)
subprocess.run(["tar", "xzf", "/content/rcdv2.tgz"], cwd=root, check=True)
setup = r"""
set -eu
trap 'echo $? > setup.exit' EXIT
nvidia-smi
df -h /content
python -m pip install -q transformers==4.57.6 'huggingface_hub<1' accelerate einops sentencepiece
export RCD_V2_PYTHON=$(command -v python)
python -u - <<'DOWNLOAD'
from huggingface_hub import snapshot_download
from scripts.run_rcd_v2_b200 import MODELS, B200_DEFAULT_MODELS_DIR
for repo, rev, folder in [v[:3] for v in MODELS.values()] + [('BAAI/bge-m3', None, 'bge-m3')]:
    print(repo, rev)
    path = snapshot_download(repo, revision=rev, allow_patterns=[
        '*.py','*.json','*.safetensors','*.model','*.txt','*.tiktoken','*.jinja','pytorch_model*.bin'
    ], ignore_patterns=['onnx/*','openvino/*'], max_workers=4)
    print(path)
    B200_DEFAULT_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    link = B200_DEFAULT_MODELS_DIR / folder
    if not link.exists():
        link.symlink_to(path)
    assert link.resolve() == __import__('pathlib').Path(path).resolve()
DOWNLOAD
export HF_HUB_OFFLINE=1
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)
qa=8
open=8
analysis_flags=()
if [[ "$gpu" == *L4* && -f /content/resume84.tgz ]]; then
    qa=2
    open=2
    cp /content/analyze_rcd_v2_l4.py scripts/analyze_rcd_v2.py
    analysis_flags+=(--l4-qctrl-s202)
elif [[ "$gpu" != *A100* ]]; then
    exit 2
fi
export RCD_V2_MAIN_ONLY=1 RCD_V2_ROLLOUT_TIMEOUT=36h USE_TF=0
if [[ -f /content/resume84.tgz ]]; then
    base=results/rcd_v2_overnight
    mkdir -p "$base/logs"
    tar xzf /content/resume84.tgz -C "$base"
    dev="$base/dev"
    echo 'START dev_qctrl seed 202' > "$base/status.log"
    rc=0
    python -u scripts/run_rcd_v2_b200.py --stage dev_qctrl --seeds 202 --main-python "$RCD_V2_PYTHON" --out-root "$dev" --workers 1 --retries 0 --batch-size-qa "$qa" --batch-size-open "$open" >"$base/logs/dev_qctrl.log" 2>&1 || rc=$?
    echo "dev_qctrl rc=$rc; START analysis" >> "$base/status.log"
    analysis=0
    python -u scripts/analyze_rcd_v2.py --results-root "$dev" --archive-mode --allow-incomplete "${analysis_flags[@]}" >"$base/logs/analyze.log" 2>&1 || analysis=$?
    echo "analysis rc=$analysis" >> "$base/status.log"
    bash scripts/overnight_rcd_v2.sh package
    echo "DEV_ONLY_STOP rollout=$rc analysis=$analysis" >> "$base/status.log"
else
    bash scripts/overnight_rcd_v2.sh
fi
"""
with (root / "setup.log").open("w") as log:
    print(subprocess.Popen(["bash", "-c", setup], cwd=root, start_new_session=True,
                           stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT).pid)
