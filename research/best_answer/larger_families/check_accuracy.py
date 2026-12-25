"""The laws of concave.py against mpmath (largest relative error 2e-11)."""
import mpmath as mp, numpy as np
from concave import *
mp.mp.dps=50
w=0
for a,b in ((.0025,3),(.5,.5),(300,800),(.0164,8103),(.0025,.0025),(3,700),(8000,.0164)):
    L=LogF([a],[b]); 
    for u in (-6,-3,-1,0,1,2.5,5):
        z=float(L.mean[0]+u*L.sd[0]*(.5)); F=mp.betainc(a,b,0,1/(1+mp.exp(-mp.mpf(z))),regularized=True) if z<0 else 1-mp.betainc(b,a,0,1/(1+mp.exp(mp.mpf(z))),regularized=True); S=1-F
        for v,t in ((L.logF(np.array([[z]]))[0,0],mp.log(F) if F>0 else None),(L.logS(np.array([[z]]))[0,0],mp.log(S) if S>0 else None)):
            if t is None: continue
            e=abs(v-float(t))/max(1,abs(float(t))); w=max(w,e)
            if e>1e-9: print(a,b,u,z,v,float(t))
for k in (1e-5,1e-2,1,30,300):
    L=LogGamma([k])
    for u in (-6,-3,-1,0,1,2.5,5):
        z=float(L.mean[0]+u*L.sd[0]*.5); x=mp.exp(mp.mpf(z))
        if x>1e7: continue
        S=mp.gammainc(k,x,mp.inf,regularized=True); F=mp.gammainc(k,0,x,regularized=True)
        for v,t in ((L.logF(np.array([[z]]))[0,0],F),(L.logS(np.array([[z]]))[0,0],S)):
            if t>0 and mp.log(t)>-300:
                e=abs(v-float(mp.log(t)))/max(1,abs(float(mp.log(t)))); w=max(w,e)
                if e>1e-9: print('G',k,u,z,v,float(mp.log(t)))
print('largest relative error',w)
