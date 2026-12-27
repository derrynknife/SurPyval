"""Small samples of pairs with values far in the tails: is the likelihood said to have no maximum, or a proven one, and does the likelihood itself agree."""
import sys,json,numpy as np,warnings,surpyval as sp; warnings.simplefilter("ignore"); from surpyval.multivariate import AMH,Clayton,Frank,Gumbel,Joe,Gaussian; from surpyval.multivariate.parametric.copula import _proof,_existence
F={"Clayton":Clayton,"Gumbel":Gumbel,"Joe":Joe,"Frank":Frank,"Gaussian":Gaussian,"AMH":AMH}; ms=[sp.Weibull.from_params([1.,1.]),sp.Weibull.from_params([1.1,.9])]; out=[]
grid={"Clayton":np.geomspace(1e-3,3e3,70),"Gumbel":1+np.geomspace(1e-3,3e3,70),"Joe":1+np.geomspace(1e-3,3e3,70),"Frank":np.r_[-np.geomspace(1e-2,1e4,60)[::-1],np.geomspace(1e-2,1e4,60)],"Gaussian":np.tanh(np.linspace(-9,9,91)),"AMH":np.linspace(-.999,.999,41)}
for i in range(int(sys.argv[2]),int(sys.argv[3])):
    r=np.random.default_rng([20462001,i]); n=str(r.choice(list(F),p=[.25,.2,.2,.15,.12,.08])); rot=int(r.choice([0,0,90,180,270])) if n in("Clayton","Gumbel","Joe") else 0; f=F[n] if rot==0 else F[n].rotated(rot); k=int(r.integers(2,6)); 
    lp=np.where(r.random((k,2))<.45,r.uniform(-28,-3,(k,2)),np.log(r.uniform(.02,.98,(k,2)))); up=r.random((k,2))<.5; p=np.exp(lp); H=np.where(up,-lp,-np.log1p(-p))
    tie=r.random(); 
    if tie<.35: H[:,1]=H[:,0]
    elif tie<.5: H[:,1]=-np.log(-np.expm1(-H[:,0]))   # the other end
    x=np.c_[H[:,0],1.1*H[:,1]**(1/.9)]; mode=r.random(); c=np.zeros((k,2),int) if mode<.35 else r.choice([0,1,-1],(k,2)) if mode<.7 else np.array([[0,1],[1,0],[1,1],[-1,-1],[0,-1],[-1,0]])[r.integers(0,6,k)]
    tl=np.full((k,2),-np.inf)
    if r.random()<.3: j=r.random(k)<.4; tl[j]=x[j]*r.uniform(.1,.95,(k,2))[j]
    d=[f._prepare_dim(ms[q],x[:,q],c[:,q],x[:,q],x[:,q],tl[:,q],np.full(k,np.inf)) for q in (0,1)]; w=np.ones(k)
    G=grid[n]; 
    with np.errstate(all="ignore"): L=np.array([-f.neg_ll([t],d,w) for t in G])
    L=np.where(np.isfinite(L),L,-np.inf); s=float(G[int(np.argmax(L))]); 
    try: way=_proof.runs_off(f,d,w)
    except Exception as e: way="error "+repr(e)[:80]
    try: ex=_existence.copula_stage(f,d,w,np.array([s])).exists
    except Exception as e: ex="error "+repr(e)[:80]
    try: q=_proof.prove(f,d,w,s); pv=None if q is None else [float(q.theta) if hasattr(q,"theta") else float(q[0]),q.short if hasattr(q,"short") else q[1]]
    except Exception as e: pv="error "+repr(e)[:80]
    lv=None
    if isinstance(pv,list) and pv[1] is not None: lv=float(-f.neg_ll([pv[0]],d,w))
    out.append([i,n,rot,way,ex if isinstance(ex,str) or ex is None else bool(ex),pv,[float(v) for v in L],lv,x.tolist(),c.tolist(),tl[:,0].tolist()])
json.dump(out,open(sys.argv[1],"w"))
