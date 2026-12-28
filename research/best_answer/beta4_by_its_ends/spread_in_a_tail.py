# Var(T | y>c) / Var(T), T = p log y + q log(1-y): sup over direction = top eigenvalue of V^-1 V_c
import numpy as np
from scipy.special import polygamma
from scipy.linalg import eigh
def quad(a,b,c):
    # y = c + (1-c)(1-e^-v ...) : integrate in logit scale
    lo=-700 if c==0 else np.log(c/(1-c)); hi=max(lo,0)+60/min(b,1)+20
    if c==0: lo=-(60/min(a,1)+20)
    z=np.linspace(lo,hi,400001); ly=-np.logaddexp(0,-z); l1=-np.logaddexp(0,z)
    w=a*ly+b*l1; w=np.exp(w-w.max()); w[0]*=.5; w/=w.sum()
    m1=w@ly;m2=w@l1
    return np.array([[w@(ly-m1)**2,w@((ly-m1)*(l1-m2))],[0,w@(l1-m2)**2]])
best=0
for a in(.01,.05,.2,.5,1,1.5,2,4,10,40,200):
    row=[]
    for b in(.01,.05,.2,.5,1,1.5,2,4,10,40,200):
        t=polygamma(1,a+b);V=np.array([[polygamma(1,a)-t,-t],[-t,polygamma(1,b)-t]]);m=0
        for c in 1/(1+np.exp(-np.linspace(-12,25,60))) if True else 0:
            Q=quad(a,b,min(c,1-1e-11));Q[1,0]=Q[0,1]; m=max(m,eigh(Q,V,eigvals_only=True)[-1])
        row.append(m)
    print(a,np.round(row,3),flush=True)
