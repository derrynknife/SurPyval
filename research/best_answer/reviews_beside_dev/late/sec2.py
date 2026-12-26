import numpy as np,warnings,surpyval as sp,sys,json,time; warnings.simplefilter("ignore")
part=int(sys.argv[1]); out=open(sys.argv[2],"w")
for s in range(700):
    if s%2!=part: continue
    r=np.random.default_rng([9110,s]); G=int(r.integers(3,8)); k=r.integers(1,4,G); g=np.repeat(np.arange(G),k); m=g.size; u=r.gamma(1,1,G)[g]; late=s%4<2; tl=np.where(r.random(m)<.5,1.,0.) if late else np.zeros(m); x=np.round(tl+3*(r.exponential(1,m)/u)**.7+.05,1 if s%3 else 0)+.1; c=(r.random(m)<.2).astype(int); Z=r.integers(0,2,(m,1))*1. if s%5<3 else None; t=time.time()
    kw=dict(tl=tl) if late else {}
    try: M=(sp.WeibullFrailty.fit(x,Z=Z,c=c,groups=g,**kw) if s%8<6 else sp.CompetingRisksFrailty.fit(x,Z,np.where(c==1,None,"a").astype(object),groups=g,**kw)); out.write(json.dumps([s,"late" if late else "exact",M.maximum,-float(M._neg_ll),np.asarray(M.params,float).tolist(),time.time()-t])+"\n")
    except Exception as e: out.write(json.dumps([s,"REF",str(e)[:60],None,None,0])+"\n")
