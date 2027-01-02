"""What ``_late_existence`` says of many small data sets, held to Theorem 20's
condition asked the long way (``test_frailty_late_existence.py``, whose seed is
another).

    PYTHONPATH=. python research/best_answer/frailty/late_existence.py 5000
"""

import sys

import numpy as np

from surpyval.tests.univariate.regression.test_frailty_late_existence import (
    held_to_it,
)

if __name__ == "__main__":
    many = int(sys.argv[1]) if len(sys.argv) > 1 else 600
    count = held_to_it(np.random.default_rng(20261226), many)
    for key, number in sorted(count.items(), key=str):
        print(*key, number)
