import sys,numpy as np
import surpyval.recurrent.nested_frailty as nf
o=nf._NestedGradient.__call__
def w(self,p):
    k=self.lik.k; p=np.asarray(p,float)
    return np.full(p.size,np.nan) if p[k]<=0 or p[k+1]<=0 else o(self,p)
nf._NestedGradient.__call__=w
sys.argv=['fits.py']+sys.argv[1:]; exec(open('nf/fits_s.py').read())
