# Fits with an offset, and a joining of branches

Seeds are fixed. Run each with `PYTHONPATH` set to the tree to test.

- `noff.py OUT PART OF N OFFSET`, `noffc.py`: fits of 16 families with every kind of row, window and option, for two trees side by side.
- `th2.py N`: Exponential and Rayleigh fits with an offset beside the best in 40 digits.
- `gof.py`: when a Gompertz with an offset has a best answer.
- `m6.py`: what fits, and competing risks fitted by each method, say; to compare a merge with both its parents.
- `fall.py OUT N PART OF`, `fallc.py`, `fall4.py`, `fall5.py`: offsets that fall without bound by spacings and least squares, each beside fits with the offset held at many distances. They read and write in a folder `parts`.
