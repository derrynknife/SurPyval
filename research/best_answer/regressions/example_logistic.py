"""Part 3's example: LogLogistic, no covariates. The slope at the limit is below 0, and yet there is a maximum."""
import math, sys, logistic as lg
from fractions import Fraction as Fr
def slope(un):
    b = sum(d for d, *_ in un)/sum(math.log(y/l) for d, y, l, _ in un); m = math.log(min(l for *_, l, _ in un)); return sum(math.exp(-b*(math.log(l)-m))-(1+d)*math.exp(-b*(math.log(y)-m)) for d, y, l, _ in un), b
def data(): return [(1, Fr(11, 10), Fr(1), 0)]+[(1, Fr(10), Fr(5), 0)]*8+[(0, Fr(8), Fr(3), 0)]*3
if __name__ == "__main__":
    un = data(); w, b = slope(un); print("slope at the limit %.4f, at rate %.4f:" % (w, b), lg.plane(un, True))
