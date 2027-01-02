# free shares (any other part): one failure at z0, one at z0-L (or +L); largest L with no upward direction
import numpy as np
from scipy.optimize import brentq
def crit(L,r0,side,n0=1.):
    # r1/r0 from the slope in c and in b
    def eq(z0):
        z1=z0+side*L; rho=-n0*(1-np.exp(z0))/(1-np.exp(z1)); return n0*(1+z0*(1-np.exp(z0)))+rho*(1+z1*(1-np.exp(z1)))
    z0=brentq(eq,1e-9,.9) if side<0 else brentq(eq,-3,-1e-9); z1=z0+side*L; rho=-n0*(1-np.exp(z0))/(1-np.exp(z1)); r1=rho*r0
    if not 0<r1<1: return None
    def Q(s): return sum(n*r*((1-r)*(1+(z-s)*(1-np.exp(z)))**2+(z-s)*(1-np.exp(z))-(z-s)**2*np.exp(z)) for n,r,z in((n0,r0,z0),(1,r1,z1)))
    S=np.linspace(-20,20,4001); return max(Q(s) for s in S),z0,r1
for side in(-1,1):
  for n0 in (1,2,5):
    best=0
    for r0 in(.5,.9,.99,1.):
        for L in np.arange(2.5,8,.05):
            try: v=crit(L,r0,side,n0)
            except ValueError: continue
            if v and v[0]<=0 and L>best: best=L; at=(r0,)+v
    print("side",side,"n0",n0,"largest L with no way up",round(best,2),at if best else "")
