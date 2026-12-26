# Trials of the growth and Littlewood-Verrall proofs

Written apart from the proofs they test. Seeds are arguments, fixed first.

- `ref.py`: the growth likelihoods in 60 digits from raw rows, and a search.
- `trial.py SEED COUNT GO,YA,RA,MO,PL,DU,CL`: fits, refusals, and fits moved
  off the top by 1e-5 to 1, against that search. `OFF=a,b` sets how late the
  `shift` samples start (powers of 10).
- `tie.py`, `tie2.py SEED COUNT`: refusals near a tie with the limit; `tie2`
  with watches that start very late.
- `peaks.py SEED COUNT`: growth fits put on a lower peak.
- `eff.py SEED COUNT`: the same on testing effort.
- `lv.py SEED COUNT`: Littlewood-Verrall.
- `old_new.py SEED COUNT FILE`, run with each version on `PYTHONPATH` into
  `bSEED` and `nSEED`, then `old_new_diff.py SEED ...`: which numbers change.
- `mini.py`, `simple.py`: small examples of failures after a late start.
- `run_doc_blocks.py FILE.rst`: runs the code blocks of a page of the docs.

Against `docs/proofs/growth.rst` (4afbd1e1c), each bound by itself:

- `bounds_alone.py cells|ends`: every ceiling and end bound against members
  inside its region (one shape, InflectionS, LittlewoodVerrall).
- `stage_bound.py`: the same for CrowAMSAADiscrete's triangles.
- `change_point_rounding.py`: the rounding of `h` in `_change_point_proof`
  against 60 digits, for late failures close to the change.
- `edge.py`: `best_inflection_exists` says a best curve exists on data for
  which `no_best_inflection` proves that there is none.
