# The chance of a window under a falling hazard (#2401)

Read at d2e88a24c, beside its parent 9b62dd653 and 0.35. Run each with `PYTHONPATH=<checkout>`; mpmath is needed where a path to it is the first argument.

- `digits400.py <mpmath> <seed> <count> <out.json>`, then `show.py`: value and slopes of single windows against 400 digits; 8 laws, PH, AFT, PO, AH.
- `al.py`: the same for AcceleratedLife. `models.py`, `crcop.py`: whole fits (PH, AFT, Distributional, competing risks, copula) against 400 digits.
- `switch.py`: the step where the sum takes over. `big.py`, `mix.py`, `late.py`: time and memory at many rows, very wide windows.
- `noise.py <law> <kind> <parameters>`: **one window far down the lower tail: the halving does not end where the rate carries rounding noise** (`noise.py Normal PH 1e8`: MemoryError at 6 GB).
- `rnd.py <from> <to> <out.json>`: random fits. Seeds 47, 65 and 77 run out of memory at d2e88a24c, and take 6 to 9 s at its parent. Set a memory limit first (`ulimit -v 5000000`).
- `cap.py`: steep hazards in windows up to 1e300 wide, at b363827ac: the limit of 200 pieces is never met; 31 of 1,500 are -inf, all with an end over 1e87 times the start (343 at the parent).

At b363827ac `noise.py` and the three seeds of `rnd.py` are mended.
