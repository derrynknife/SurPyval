# The code of the Uniform on any rows

Run from the folder above a folder `ua` that holds these scripts, with `PYTHONPATH` at the code
to be read and `OMP_NUM_THREADS=1`.

- `lib.py`: the likelihood written from the data, and a search through every cell.
- `run.py OUT FROM TO`: small samples of every kind of row and window beside it; `cmp.py` and
  `uniq.py` judge the answers and the refusals; `show.py K` and `flat.py K` one sample.
- `mid.py`: 25 to 200 rows. `more.py`: the time.
- `min.py`: the samples that were refused though they have one answer, and the crash.
- `turn.py FROM TO`: each sample turned round, reordered, shifted and scaled. `eq.py`: failures
  and running units beside the root in 40 digits. `e3.py`: a few samples by hand.
- `api.py`, `api2.py`, `inside.py`: what else can be asked of the fit, and a Uniform inside
  other models, to be compared between two heads.
