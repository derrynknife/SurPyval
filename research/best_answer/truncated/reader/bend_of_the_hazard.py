# the size of the normal's h'' on [-4, 4], enclosed: h rises, so each cell has h between its ends
from mpmath import mp,mpf,iv
mp.dps=20;iv.dps=20
def h(x): return mp.npdf(x)/mp.ncdf(-x)
import math
n=16000;top=0;at=None
x=[mpf(-4)+mpf(8)*k/n for k in range(n+1)];H=[h(v) for v in x]
for k in range(n):
    # H'' = h (2 h^2 - 3 v h + v^2 - 1) = h (g^2 + h' - 1), g = h - v falls, h' = h g rises (h'' > 0)
    g_lo,g_hi=H[k+1]-x[k+1],H[k]-x[k]
    hi=H[k+1]*(g_hi**2+H[k+1]*g_lo-1)
    if hi>top:top,at=hi,x[k]
print('h'' on [-4,4] is at most',mp.nstr(top,8),'near',mp.nstr(at,6))
print('h(-4)=',mp.nstr(h(mpf(-4)),6))
