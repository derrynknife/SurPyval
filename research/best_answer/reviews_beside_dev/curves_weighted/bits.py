"""Scales, bits that must not move, late entry with nobody at risk in between, one unit, heavy ties. Prints hex digests by kind, and by-tree lines."""
import hashlib,warnings,numpy as np,surpyval as sp,pickle,sys; warnings.simplefilter("ignore"); print(sp.__file__[:22]); F=dict(KM=sp.KaplanMeier,NA=sp.NelsonAalen,FH=sp.FlemingHarrington); H={}; O={}
def h(k,*a):
    H.setdefault(k,hashlib.sha256()); [H[k].update(np.nan_to_num(np.asarray(v,float),nan=-7.).tobytes()) for v in a]
sc=0.;gap=0;kept=0
for j in range(500):
    r=np.random.default_rng([281228,44,j]); n=int(r.integers(1,25)); x=r.exponential(1,n); x=np.ceil(4*x) if j%2 else x; c=(r.uniform(size=n)<.25)*1; c[0]=0; w=[np.exp(r.normal(0,1,n)),r.choice([1.,100.],n),r.choice([1.,1e-9],n)][j%3]; tl=np.where(r.uniform(size=n)<.6,x*r.uniform(.5,1,n)*.999,0) if j%4<2 else np.zeros(n); m=r.integers(1,4,n); ages=np.unique(x); e=np.where(c==0,np.where(r.uniform(size=n)<.5,"a","b"),None).astype(object)
    for k,f in F.items():
        a=f.fit(x,c=c,tl=tl); h(k+" without w",a.R,a.greenwood,a.cb(ages)); a=f.fit(x,c=c,n=m,tl=tl); h(k+" counts",a.R,a.greenwood,a.cb(ages))
        q=[f.fit(x,c=c,n=m,tl=tl,w=w*s) for s in(1.,.01,100.)]; O[j,k]=(q[0].x,q[0].R,q[0].greenwood)
        for b in q[1:]:
            u,v=np.nan_to_num(np.asarray(q[0].cb(ages)),nan=-7),np.nan_to_num(np.asarray(b.cb(ages)),nan=-7); sc=max(sc,np.max(np.abs(u-v)))
        # the count says that nobody is left -> exactly 0 from there on
        if k=="KM":
            z=0
            for s,R in zip(q[0].x,q[0].R):
                A=(tl<s)&(x>=s); D=A&(x==s)&(c==0); z=z or (A.sum()==D.sum() and D.any()); 
                if z: gap+=1; notz=globals().get("notz",0)+(R!=0.)
                else: kept+=R>0
    if len({v for v in e if v})==2:
        C=[sp.CompetingRisks.fit(x,e,c=c,n=m,tl=tl,w=w*s) for s in(1.,.01,100.)]; sc=max(sc,*(np.max(np.abs(C[0].cif_var-q.cif_var)) for q in C[1:])); O[j,"AJ"]=(None,C[0].CIF,C[0].cif_var); A=sp.CompetingRisks.fit(x,e,c=c,n=m,tl=tl); h("AJ counts",A.CIF,A.cb(ages[:-1] if len(ages)>1 else ages,event="a"))
    if n>5:
        g=np.arange(n)%2
        try: T=sp.logrank(x,g,c=c,w=w); h("logrank",T.statistic,T.p_value) if T is not None else None
        except Exception as E: h("logrank "+type(E).__name__,0)
        X=np.c_[x,x*1.5]; 
        try: T=sp.Turnbull.fit(X,c=np.full(n,2),w=w); h("Turnbull",T.R)
        except Exception as E: h("Turnbull "+type(E).__name__,0)
for k in sorted(H): print(k,H[k].hexdigest()[:16])
print("bounds by scale, at most",sc,"| times after nobody is left",gap,"before",kept); pickle.dump(O,open(sys.argv[1],"wb"))
print("not exactly 0 there:",notz)
m=sp.KaplanMeier.fit([1,2,5,6],tl=[0,0,3,3],w=[.7,.1,.2,.3]); print("text's example",m.sf([1,2,5,6])); m=sp.KaplanMeier.fit([5.],w=[3.]); print("one unit",m.sf([4,5]),m.cb([5.]),sp.NelsonAalen.fit([5.],w=[3.]).cb([5.]).tolist())
