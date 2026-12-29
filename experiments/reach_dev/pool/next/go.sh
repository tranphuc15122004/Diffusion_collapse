#!/usr/bin/env bash
# One Colab A100 from start to end: ask, upload, run, copy back, hand back. Run from this folder.
cd "$(dirname "$0")" || exit 2
C="$HOME/bienkieu_env/bin/colab"; mkdir -p run && cp ../../colab_runs/llada2_mini_20261229/ask.sh run/ && mkdir -p run/req
tar -czf run/probe.tar.gz probe.py items.jsonl
( cd run && bash ask.sh probe 0 ) || { echo "NO MACHINE"; exit 4; }
s=$(head -1 run/won-probe | cut -d' ' -f1); echo "$(date +%T) GOT $s"
trap '"$C" stop -s "$s" < /dev/null && echo "$(date +%T) HANDED BACK" || echo "COULD NOT HAND BACK $s"' EXIT
for x in $(tail -n +2 run/won-probe | cut -d' ' -f1); do "$C" stop -s "$x" < /dev/null; done
"$C" upload -s "$s" run/probe.tar.gz /content/probe.tar.gz < /dev/null || exit 5
"$C" ssh -s "$s" -- "export LD_LIBRARY_PATH=/usr/lib64-nvidia PATH=/opt/bin:/usr/local/bin:\$PATH; mkdir -p /content/next && cd /content/next && tar -xzf ../probe.tar.gz && python3 -m pip install -q --no-deps --target deps transformers==4.52.4 tokenizers==0.21.4 huggingface_hub==0.36.2 && HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONPATH=deps timeout 5400 python3 -u probe.py" < /dev/null > run/run.log 2>&1
for m in llada dream; do "$C" ssh -s "$s" -- "cat /content/next/scores_$m.jsonl" < /dev/null > run/scores_$m.jsonl; done
tail -3 run/run.log; wc -l run/scores_*.jsonl
