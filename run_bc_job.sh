cd /home/binjie/yyl/wbcmimic_og
OMNIGIBSON_HEADLESS=True timeout 1800 /home/binjie/anaconda3/envs/behavior/bin/python -u run_bc.py --outdir runs/BC_official_20261113_root04
rc=$?
if test "$rc" -eq 0; then
  /home/binjie/anaconda3/envs/behavior/bin/python -c 'import json,sys; sys.exit(0 if json.load(open("runs/BC_official_20261113_root04/BC_summary.json"))["status"] == "PASS" else 1)'
  rc=$?
fi
printf "%s\n" "$rc" > runs/BC_official_20261113_root04.exit
exit "$rc"
