"""The same data in units of 1e-6, 1 and 1e6, with counts and running units."""
import sys,warnings,collections as C,numpy as np,surpyval as sp; sys.path.insert(0,"rest"); from gu3 import LL
warnings.simplefilter("ignore"); print(sp.__file__[:23]); cnt=C.Counter(); offs=0; lab=0; far=0; dl=0
for i in range(300):
    r=np.random.default_rng([281228,26,i]); m=int(r.choice([3,4,6,10,30])); k=10**r.uniform(-3.2,-1.3); e=np.clip(-r.exponential(1/k/np.log(10),m)+r.uniform(0,200),-294,294); x=10.**e; c=(r.uniform(size=m)<r.choice([.2,.5]))*1; n=r.integers(1,4,m)*np.where((c==1)&(i%3==0),1000,1)
    if (c==0).sum()<2: c[:2]=0
    if i%3: x[np.argmin(x)]=1e-294; c[np.argmin(x)]=1
    if len(set(x[c==0]))<2: continue
    g=[]
    for u in(1e-6,1.,1e6):
        f=sp.Gamma.fit(x*u,c=c,n=n); near=bool((f.params[1]*(x*u)[c==1]<2.3e-308).any()); v=float(LL(f.params[0],np.log(f.params[1]),np.c_[x*u,x*u],c,n,np.zeros(m),np.full(m,np.inf))); bad=abs(v-f.log_likelihood)>1e-9*max(1,abs(v)); offs+=bad; cnt[u,"near" if near else "far",f.optimizer=="direct",f.maximum,"OFF" if bad else ""]+=1; g.append((f.params[0],f.maximum,v+n[c==0].sum()*np.log(u),f.params[1]*u))
    lab+=len({q[1] for q in g})>1; far=max(far,*(abs(q[0]/g[1][0]-1) for q in g)); dl=max(dl,*(abs(q[2]-g[1][2])/max(1,abs(q[2])) for q in g))
for q in sorted(cnt.items(),key=str): print(q)
print("values off",offs,"; labels differ between units in",lab,"sets; shape by at most",far,"; log-likelihood by a share of",dl)
