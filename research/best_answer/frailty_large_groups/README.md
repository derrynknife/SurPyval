# Shared frailty of very large groups that do not differ

The variance is searched as its log. The last search takes at most ten Newton
steps of at most 1 in that log, and without AVX-512 it ran out of them on the
way to a variance of 0, with likelihood still to gain: "unverified", which was
right. The search now goes on where a fit is still "unverified" after all else,
its variance is under 1e-6 and the likelihood rises towards 0.

- `scan.py`: fits of 2 to 8 groups of 15,000 to 30,000, against the closed form
  at a variance of 0.
- `fsw.py k n out N`: N mixed fits, those with number k modulo n, one line of
  JSON each; `fcmp.py folder` compares files `fsw.<fl or flb>.<a or h>.<k>`
  (new or old code, with or without AVX-512). 600 fits: all the same.
- Without AVX-512: `OPENBLAS_CORETYPE=Haswell` and
  `NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR"`, both of them.

Still open:

1. Large groups with a tiny real variance (4e-6 to 3e-5; seeds 2 and 4 of
   `scan.py`) stop about 4e-3 nats short on every processor. They say
   "unverified".
2. After the search has gone on, the variance alone has moved: the other
   parameters can be 3e-6 nats from their best. A last Newton step of them with
   the variance held would finish it.
3. The competing-risks shared frailty has a search of its own. Not looked at for
   the same cause; the first to do.
