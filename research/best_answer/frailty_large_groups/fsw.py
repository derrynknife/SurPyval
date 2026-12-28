import sys,json,time,warnings,numpy as np,surpyval as sp
k,n,out=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
fams=("gamma","inverse_gaussian","positive_stable","lognormal")
from surpyval.univariate.regression.frailty.frailty_fitter import FrailtyFitter
D=("Weibull","Exponential","LogNormal","LogLogistic","Gompertz","Gamma")
with open(out,"w") as h:
    for s in range(k,int(sys.argv[4]),n):
        g=np.random.default_rng([2511,s]); fam=str(g.choice(fams)); d=str(g.choice(D,p=[.35,.25,.1,.1,.1,.1])); G=int(g.choice([2,5,20,60])); per=int(g.choice([2,5,20,200,2000],p=[.3,.3,.2,.15,.05])); 
        if G*per>20000: per=200
        if d=="Gamma" and G*per>500: per=5
        N=G*per; gr=np.repeat(np.arange(G),per); th=float(g.choice([0,0,0,.02,.5])); u=np.repeat(g.gamma(1/th,th,G) if th else np.ones(G),per)
        Z=g.normal(size=(N,1)) if g.random()<.5 else None; base=np.exp(.4*Z[:,0]) if Z is not None else 1.
        x=10*(g.exponential(size=N)/u/base)**(1/1.5); c=(g.random(N)<g.choice([0,.3])).astype(int); kw=dict(c=c,groups=gr)
        if Z is not None: kw["Z"]=Z
        if g.random()<.4: tl=x*g.uniform(0,.9,N); kw["tl"]=tl
        r={"s":s,"what":f"{fam} {d} {G}x{per} th{th} {'Z' if Z is not None else ''} {'late' if 'tl' in kw else ''}"}; t=time.time()
        with warnings.catch_warnings(record=True) as W:
            warnings.simplefilter("always")
            try:
                m=FrailtyFitter.create(getattr(sp,d),fam).fit(x,**kw); r.update(m=m.maximum,p=[*map(float,m.dist_params),*map(float,m.beta),float(m.theta)],ll=float(m._neg_ll))
            except Exception as e: r["e"]=repr(e)[:150]
        r["w"]=sorted(str(w.message)[:60] for w in W); r["t"]=round(time.time()-t,3); h.write(json.dumps(r)+"\n"); h.flush()
