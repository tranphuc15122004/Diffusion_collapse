#!/bin/bash
# usage: pull.sh folder glob out.gz   gathers finished cells on the server into one small file and copies it here
timeout 40 ssh aiotlab_3gpus_maianh "cd ~/dc_headstrat; ~/bk_env/bin/python gather.py $1 '$2' /tmp/dc_$$.gz" && scp -q aiotlab_3gpus_maianh:/tmp/dc_$$.gz "$3" && timeout 10 ssh aiotlab_3gpus_maianh "rm /tmp/dc_$$.gz"
