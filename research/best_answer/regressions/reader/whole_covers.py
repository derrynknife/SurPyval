# in whole proofs of PO(GumbelLEV) and PH(GumbelLEV): arcs that "fall" by the head's rule and not by the mended one; and whether the verdict changes
import sys,time,warnings,importlib.util,numpy as np,surpyval as sp
from surpyval.univariate.regression import _baseline_cover as c
q=importlib.util.spec_from_file_location("surpyval.univariate.regression._bc2",sys.argv[2]); m=importlib.util.module_from_spec(q); sys.modules[q.name]=m; q.loader.exec_module(m)
warnings.simplefilter("ignore"); np.seterr(all="ignore"); rng=np.random.default_rng([7,int(sys.argv[1])]); t0=time.time()
old,new=c.Problem._never_rises,m.Problem._never_rises; T=dict(arcs=0,lean=0); use=[True]
def both(self,*a):
    x,y=old(self,*a),new(self,*a); T["arcs"]+=len(x); T["lean"]+=int(np.sum(x&~y)); return x if use[0] else y
c.Problem._never_rises=both
F=[sp.PO(sp.GumbelLEV),sp.PH(sp.GumbelLEV)]; fits=pr=touched=ch=0; big=0
while time.time()-t0<50:
    f=F[0] if rng.random()<.8 else F[1]; n=int(rng.integers(5,25)); Z=np.c_[rng.integers(0,2,n),rng.normal(size=n).round(1)][:,:int(rng.integers(1,3))]
    x=np.round(rng.gumbel(20,4,n),1); k=rng.choice([0,1,-1],n,p=[[1,0,0],[.7,.2,.1],[.3,.3,.4]][int(rng.integers(3))])
    if np.sum(k==0)<2: continue
    r=[]
    try:
        mod=f.fit(x,Z,c=k); b0=T["lean"]
        for use[0] in (True,False): 
            g=mod.maximum_check(); r.append((g.gap,g.maximum_exists))
            if use[0]: led=T["lean"]-b0
    except Exception as e: continue
    fits+=1; pr+=r[0][0] is not None; touched+=led>0; ch+=(r[0][0] is None)!=(r[1][0] is None); big=max(big,abs((r[0][0] or 0)-(r[1][0] or 0)))
print(sys.argv[1],"fits",fits,"proven",pr,"with an arc that leans on it",touched,"verdict changes",ch,"gap changes by",big,T)
