# Counting peaks by a convergent sum (prototype, not part of the package)

`product.py`: the number of level points as a product over two rings of points. `ovals.py`: the method that was tested, which splits ovals until each holds one level point or none. `digits.py`: the same with as many digits as it takes. `merge2.py`: data next to the switch from two peaks to one. `lognormal.py`: another family. `make.py`, `many.py`, `hold.py`: the data sets.

Nothing here is proven: not the size of the error after N points, not that the best scale is smooth inside an oval, and not what the curve does beyond the ends. The scripts expect a checkout of the package beside them (`sys.path` at the top of `core2.py`).
