"""What the rule allows, not what the climbs leave: from the exact top of a
flat LogNormal of exact failures step off in the direction that moves the slope
most, to a promise of _LEFT*(1+|value|), and read the slope's error as a share
of its terms.  Units in groups with a law each; n >= 1.  python allowed.py LAST"""
import sys,numpy as np
import surpyval.utils.windowed_maximum_proof as W
w=[]
for seed in range(int(sys.argv[1])):
    r=np.random.default_rng([seed,77]); G=int(r.integers(2,5)); n=np.round(10**r.uniform(0,r.choice([1,3,6]),G)); l=r.random(G)*.5; s=l+10**r.uniform(-2,-.31,G); s,l=s/s.max(),l/s.max()
    eta=1/(s-l); f=n@(np.log(eta)-1); up=n*(s/eta+1/eta**2); dn=n*((s*s-l*l)/2+(s-l)/eta); size=(up+dn).sum()
    B=n/eta**2; dT=-n*(l/eta**2+2/eta**3); D=np.sqrt(np.sum(dT**2/B)); lam=np.sqrt(W._LEFT*(1+abs(f))); w.append((lam*D/size,seed,f,n.max(),lam/size**0*D/up.sum()/lam))
w=np.array(w); print("share allowed: max %.2g; over 6e-9: %d, over 1e-8: %d, over 1e-6: %d of %d; error/(lam*terms up) at most %.3g"%(w[:,0].max(),(w[:,0]>6e-9).sum(),(w[:,0]>1e-8).sum(),(w[:,0]>1e-6).sum(),len(w),w[:,4].max())); print(w[np.argmax(w[:,0])])
