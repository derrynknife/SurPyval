#!/bin/bash
# usage: run_one.sh "<test node id suffix>"; one study, cells and log kept, runtime recorded
S=/tmp/claude-0/s/483882074199/scratchpad/calibration-wip
cd /home/user/SurPyval
export SURPYVAL_CALIBRATION_CELLS=$S/cells SURPYVAL_CALIBRATION_POOL=3
F=surpyval/tests/calibration/test_coverage_gamma_lognormal.py
t="$1"
n=$(echo "$t" | tr '[]' '__')
start=$(date +%s)
nice -n 10 python -m pytest --run-calibration "$F::$t" -q -s -p no:cacheprovider -o faulthandler_timeout=0 > $S/logs/gl_$n.log 2>&1
rc=$?
echo "$t rc=$rc seconds=$(( $(date +%s) - start ))" >> $S/gl_times.log
tail -3 $S/logs/gl_$n.log
