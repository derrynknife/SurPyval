#!/bin/bash
P=/tmp/claude-0/s/033617894777/scratchpad; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENBLAS_CORETYPE=Haswell NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR"; L=$P/na/rest_v11.log; rm -f $L
cd $P/cm; timeout 900 $P/v11/bin/python -m pytest -v -n 4 -p no:cacheprovider surpyval/tests/recurrent/test_memory_counts.py > $P/na/cm_v11_memory.out 2>&1; echo "$? merged: $(tail -1 $P/na/cm_v11_memory.out)" >> $L
cd $P/c2; for f in $(git ls-files surpyval/tests | grep "counts.*\.py$\|test_truncated_maximum.py$" | sed '1,/test_memory_counts/d'); do o=$P/na/c2_v11_$(basename $f .py).out
 timeout 1500 $P/v11/bin/python -m pytest -v -n 4 -p no:cacheprovider $f > $o 2>&1; echo "$? $(basename $f) $(tail -1 $o | cut -c1-100)" >> $L; done; echo DONE >> $L
