"""The inequalities with numbers in the proofs of Theorems 1 and 4, on grids. A check of the arithmetic, not a proof."""
import numpy as np
E=np.exp
# Theorem 1: nu>=1, L=nu+2.7
worst=[9,9,9]
for nu in np.r_[np.arange(1,6,.05),np.arange(6,200,1.)]:
    t=np.r_[np.linspace(nu+2.7,nu+12,4000),np.geomspace(nu+12,1e4,500)]
    # a failure before: z = zp - t, zp <= .8066 at first, then e^zp <= 1 + (1+1/u)/L
    u0=t*(1-E(.8066-t))-1; ez=1+(1+1/u0.min())/(nu+2.7); e=ez*E(-t); u=t*(1-e)-1; worst[0]=min(worst[0],(u-nu-1-(1+t*t*e)/u).min())
    T=t[t<300]; x=E(T-1.35); u=T*(x-1)-1; worst[1]=min(worst[1],(u-nu-1-(1+T*T*x)/u).min())
print("Theorem 1, before and after:",worst[:2])
# Theorem 4: m/n0 = q, L smallest with L>=nu+3, e^L >= 8 q L^2
w=[9]*4
for nu in np.r_[np.arange(1,6,.1),np.arange(6,60,1.)]:
    for q in np.r_[0,np.geomspace(1e-3,1e9,60)]:
        L=nu+3
        while E(L)<8*q*L*L: L+=.001
        t=np.linspace(L,L+30,3000); eta1=13.72*q*E(-L); ez=1+(1+L*eta1)*(1+1/(L*(1-3.6*E(-L))-1))/L; eta=q*E(ez-1-L)/(1-E(-L))
        e=ez*E(-t); u=t*(1-e)-1; w[0]=min(w[0],(u-(1+L*eta)*nu-1-(1+t*t*e)/u).min()-L*L*eta)
        k=2.6; u=k*t-1; w[1]=min(w[1],(u-(1+L*eta)*nu-1-(1+t*t*(k+1))/u).min()-L*L*eta)
        w[2]=min(w[2],(3.6*t-(1+L*eta)*nu-1-t).min()-L*L*eta); w[3]=min(w[3],E(L)*(L-1.08)-36.6*q*L if q else 9)
print("Theorem 4, before, after, running after, no failure at p:",w)
for q in np.geomspace(1e-3,1e12,2000):
    L=6+1.25*np.log(max(q,1)); assert E(L)>=8*q*L*L
