"""Unusual counts, on two versions: python unusual.py OUT PART PARTS"""
import json,sys,time,warnings,numpy as np
import surpyval as sp
np.seterr(all="ignore"); inf=np.inf
def windows(rng,fam,N,lo,hi):
    if fam=="nb": k=1+rng.poisson(rng.gamma(rng.choice([.5,2,8]),1,8*N)*rng.choice([.5,3,15]))
    else:
        p=rng.beta(rng.choice([.5,1,3]),rng.choice([.5,2,8]),8*N); k=rng.geometric(np.maximum(p,1e-3))
    tl=rng.choice(lo,8*N); tr=rng.choice(hi,8*N); ok=(k>tl)&(k<=tr); i=np.flatnonzero(ok)[:N]; return k[i].astype(float),tl[i].astype(float),tr[i].astype(float)
def sets():
    for s in range(14):
        rng=np.random.default_rng([s,83])
        for fam in ("nb","bg"):
            for nm,lo,hi in (("late",[0,1,2,5],[inf]),("ends",[0],[6,10,inf]),("shut",[0],[8]),("both",[0,1,3],[7,12,inf]),("far",[0,20],[60,inf]),("alllate",[1,2],[inf])):
                x,tl,tr=windows(rng,fam,int(rng.choice([4,12,60])),lo,hi)
                if x.size==0: continue
                cut=rng.choice([3,8,30]); c=np.where((x>cut)&(tl<cut)&(tr>cut),1,0); y=np.where(c==1,cut,x)
                l=(rng.random(x.size)<.2)&(c==0); c=np.where(l,-1,c)
                yield f"{fam}-{nm}{s}",dict(x=y,c=c,tl=tl,tr=tr)
    I=lambda *v: [float(z) for z in v]
    U={"one unit late":dict(x=[5.],tl=[2.]),"one unit ends":dict(x=[2.],tr=[5.]),"one running":dict(x=[5.],c=[1],tl=[2.]),"alike late":dict(x=[4.]*9,tl=[1.]*9),"alike ends":dict(x=[4.]*9,tr=[8.]*9),
     "at the entry":dict(x=[3.,4,6],tl=[2.,3,5]),"at the end":dict(x=[3.,4,6],tr=[3.,4,6]),"at both":dict(x=[3.,4,6,2],tl=[2.,3,0,0],tr=[inf,inf,6,2]),"one failure late":dict(x=[4.]+[9.]*20,c=[0]+[1]*20,tl=[2.]*21),"one failure ends":dict(x=[4.]+[9.]*20,c=[0]+[1]*20,tr=[20.]*21),
     "one failure, one late":dict(x=[4.]+[9.]*20,c=[0]+[1]*20,tl=[0.]*20+[3.]),"huge":dict(x=[1e4,2e4,5e4,3e3],tl=[10.,0,100,0]),"huge ends":dict(x=[1e4,2e4,5e4,3e3],tr=[1e5]*4),"long":dict(x=[1000.,2000,2900,30,400],tl=[10.,0,100,0,0]),"long ends":dict(x=[1000.,2000,2900,30,400],tr=[3000.]*5),
     "two counts":dict(x=[2.,3],n=[5000,1],tl=[1.,1]),"weights":dict(x=[1.,2,3,5,9],n=[10**6,10**5,10**4,10**3,100],tr=[12.]*5),"zero weight":dict(x=[1.,2,3,5,9],n=[3,0,2,2,1],tr=[12.]*5),"all left":dict(x=[4.,5,6],c=[-1]*3,tl=[0.,1,1]),"all right":dict(x=[4.,5,6],c=[1]*3,tl=[0.,1,1]),
     "left and right":dict(x=[4.,5,6,3,7],c=[-1,1,-1,1,1],tl=[0.,1,1,0,2]),"half window":dict(x=[2.,3,5,6,9],tl=[.5,1.5,.5,0,2.5]),"intervals":dict(x=[[1,3],[2,2],[4,8],[3,3],[6,9]],c=[2,0,2,0,2],tr=[10.]*5),"runs only after 1":dict(x=[1.,1,1,5,5],c=[0,0,0,1,1],tl=[0.,0,0,2,2]),
     "first or never":dict(x=[1.,1,1,1,5,5],c=[0,0,0,0,1,1],tr=[4.,4,inf,inf,inf,inf]),"alike shut":dict(x=[1.]*6,tr=[4.]*6),"geometric":dict(x=np.repeat([1.,2,3,4,5],[16,8,4,2,1]),tr=np.full(31,40.))}
    for k,v in U.items(): yield k,v
rows=list(sets()); part,parts=int(sys.argv[2]),int(sys.argv[3]); out=open(sys.argv[1]+f".{part}","w")
F={"NB":sp.NegativeBinomial,"BG":sp.BetaGeometric,"Geo":sp.Geometric,"DW":sp.DiscreteWeibull}
for i,(name,d) in enumerate(rows):
    if i%parts!=part: continue
    for f,D in F.items():
        if f in("Geo","DW") and i%5: continue
        t=time.time()
        with warnings.catch_warnings(record=True) as W:
            warnings.simplefilter("always")
            try: m=D.fit(**d); r=dict(ll=-float(m.neg_ll()),max=m.maximum,p=np.asarray(m.params).tolist(),gap=getattr(m,"maximum_gap",None))
            except Exception as e: r=dict(err=type(e).__name__,msg=str(e))
        r.update(name=name,f=f,t=time.time()-t,w=sorted({str(w.message) for w in W})); 
        if "err" not in r and hasattr(m,"maximum_check"):
            t=time.time(); 
            try: k=m.maximum_check(); r["check"]=k.status; r["tc"]=time.time()-t
            except Exception as e: r["check"]="ERR "+str(e)
        out.write(json.dumps(r,default=float)+"\n"); out.flush()
