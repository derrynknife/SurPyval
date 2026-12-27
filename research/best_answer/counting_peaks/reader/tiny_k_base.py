# failures seen only by age 1: best k -> 0 where mean(e^{p b})=1/2 at b=1/mean(-p)
from count_all import *
from scipy.optimize import brentq
base=np.array([.05,.12,.3,.5,.8,1.1,1.9])
def f(e):   # move the largest
    y=np.append(base,e); b=1/y.mean(); return np.exp(-b*y).mean()-.5
print([round(f(e),4) for e in (.01,.5,1,2,4,8)])
