#!/bin/bash
S=/tmp/claude-0/-home-user/7e45a2f3-a3ae-558a-887e-f118a0a0bba7/scratchpad
source /home/user/venv-sp030/bin/activate
cd /home/user/wt-cal-gl
export SURPYVAL_CALIBRATION_CELLS=$S/cells_gl SURPYVAL_CALIBRATION_POOL=3
F=surpyval/tests/calibration/test_coverage_gamma_lognormal.py
for t in "test_likelihood_ratio_coverage[LogNormal-complete]" "test_likelihood_ratio_coverage[LogNormal-right]" "test_likelihood_ratio_coverage[LogNormal-interval]" "test_likelihood_ratio_coverage[LogNormal-truncated]" "test_likelihood_ratio_coverage[Gamma-complete]" "test_likelihood_ratio_coverage[Gamma-right]" "test_likelihood_ratio_coverage[Gamma-interval]" "test_likelihood_ratio_coverage[Gamma-truncated]" "test_bootstrap_coverage[LogNormal-complete]" "test_bootstrap_coverage[LogNormal-right]" "test_bootstrap_coverage[LogNormal-truncated]" "test_bootstrap_coverage[Gamma-complete]" "test_bootstrap_coverage[Gamma-right]" "test_bootstrap_coverage[Gamma-truncated]"; do
  n=$(echo "$t" | tr '[]' '__')
  start=$(date +%s)
  nice -n 10 python -m pytest --run-calibration "$F::$t" -q -s -p no:cacheprovider -o faulthandler_timeout=0 > $S/gl_$n.log 2>&1
  echo "$t rc=$? seconds=$(( $(date +%s) - start ))" >> $S/gl_times.log
done
echo ALLDONE >> $S/gl_times.log
