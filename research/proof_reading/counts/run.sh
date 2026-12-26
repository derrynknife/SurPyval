#!/bin/bash
# run.sh TREE HEAD PYTHON: the head's own test files, without AVX-512
P=/tmp/claude-0/s/033617894777/scratchpad; cd $P/$1; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENBLAS_CORETYPE=Haswell NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR"
for f in $(git diff --name-only $(git merge-base $2 origin/dev) $2 -- surpyval/tests | grep "test_.*py"); do
  o=$P/na/$1_$3_$(basename $f .py)_$(basename $(dirname $f)).out; s=$SECONDS
  timeout 3000 $P/$3/bin/python -m pytest -v -n 2 -p no:cacheprovider $f > $o 2>&1; echo "$? $((SECONDS-s))s $f $(tail -1 $o | cut -c1-120)" >> $P/na/$1_$3.log
done; echo DONE >> $P/na/$1_$3.log
