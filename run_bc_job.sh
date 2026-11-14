#!/usr/bin/env bash
set -e
cd /home/binjie/yyl/wbcmimic_og
run_name="${1:?usage: run_bc_job.sh RUN_NAME}"
out="runs/${run_name}"
test ! -e "$out" || { printf 'Output already exists: %s\n' "$out" >&2; exit 2; }
OMNIGIBSON_HEADLESS=True timeout 1800 /home/binjie/anaconda3/envs/behavior/bin/python -u run_bc.py --outdir "$out"
rc=$?
if test "$rc" -eq 0; then
  /home/binjie/anaconda3/envs/behavior/bin/python -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["status"] == "PASS" else 1)' "$out/BC_summary.json"
  rc=$?
fi
printf "%s\n" "$rc" > "${out}.exit"
exit "$rc"
