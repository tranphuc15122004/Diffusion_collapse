#!/usr/bin/env bash
# far.sh 'command': runs it on the machine that is held (Colab allows one ssh at a time, so calls wait for each other)
cd "$(dirname "$0")" || exit 2
s=$(cat session 2> /dev/null) || { echo "no machine"; exit 4; }
for k in $(seq 300); do mkdir lock 2> /dev/null && break; sleep 1; done; trap 'rmdir lock 2> /dev/null' EXIT
"$HOME/bienkieu_env/bin/colab" ssh -s "$s" -- "export LD_LIBRARY_PATH=/usr/lib64-nvidia PATH=/opt/bin:/usr/local/bin:\$PATH; cd /content/next 2> /dev/null; $1"
