#!/bin/bash
# counts.sh PYTHON: counts test files on 1d073aeda, without AVX-512
P=/tmp/claude-0/s/033617894777/scratchpad; cd $P/c2; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENBLAS_CORETYPE=Haswell NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR"
for f in $(git ls-files surpyval/tests | grep "counts.*\.py$\|test_truncated_maximum.py$"); do
  o=$P/na/c2_$1_$(basename $f .py).out; s=$SECONDS
  timeout 3000 $P/$1/bin/python -m pytest -v -n 2 -p no:cacheprovider $f > $o 2>&1; echo "$? $((SECONDS-s))s $f $(tail -1 $o | cut -c1-120)" >> $P/na/c2_$1.log
done; echo DONE >> $P/na/c2_$1.log
