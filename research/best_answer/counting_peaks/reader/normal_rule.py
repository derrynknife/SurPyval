"""The 120-point rule of normal_ceiling.py against mpmath over the whole stretch, kinks split. Seed 20261230."""
import numpy as np, mpmath as mp, normal_ceiling as nc
mp.mp.dps=30; rng=np.random.default_rng(20261230); E={'mean/sd':[], 'var':[], '|f|^3':[], '|y|^3':[],'moved |f|^3':[]}
for _ in range(120):
    p,q=np.sort(rng.uniform(0,1,2)); k=float(np.exp(rng.uniform(-3,8))); eta=k*rng.uniform(-1,2); turn=rng.uniform(-1,2)
    if rng.random()<.4:q=np.inf
    if rng.random()<.2:p=-np.inf
    A,t,w,L=nc.Stretches(np.array([p]),np.array([q])).nodes(np.array([k]),np.array([eta]))
    A=A[0,0];t=t[0,0];w=w[0,0]; mean=(w*t).sum(); y=t-mean; Y=A+mean; var=(w*y*y).sum(); fy=lambda y:(turn-Y)*y-(y*y-var)/2
    sd=np.sqrt(var); f=fy(y); d=2/max(abs(f).max(),1e-9)
    lo=max(p-A,-60*sd) ; hi=min(q-A,60*sd)
    disc=(turn-Y)**2+var; rts=[mean+(turn-Y)+s*np.sqrt(disc) for s in(-1,1)]
    dens=lambda x:mp.exp((eta-k*A)*x-k*x*x/2)
    pts=sorted({lo,hi,*[float(z) for z in np.linspace(max(lo,-10*sd),min(hi,10*sd),14)],*[z for z in rts+[mean,0.] if lo<z<hi]})
    I=lambda g:mp.quad(lambda x:g(x)*dens(x),pts)
    Z=I(lambda x:1)
    E['mean/sd'].append(float(abs(I(lambda x:x)/Z-mean)/sd)); E['var'].append(float(abs(I(lambda x:(x-mean)**2)/Z/var-1)))
    E['|f|^3'].append(float((w*abs(f)**3).sum()/(I(lambda x:abs(fy(x-mean))**3)/Z)-1)); E['|y|^3'].append(float((w*abs(y)**3).sum()/(I(lambda x:abs(x-mean)**3)/Z)-1))
    E['moved |f|^3'].append(float((w*np.exp(d*f)*abs(f)**3).sum()/(I(lambda x:abs(fy(x-mean))**3*mp.exp(d*fy(x-mean)))/Z)-1))
for n,v in E.items(): v=np.array(v);print(n,'most below %.2e, most above %.2e'%(v.min(),v.max()),'below by over 3e-6:',(v<-3e-6).sum(),'of',len(v))
