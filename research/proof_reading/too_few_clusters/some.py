import sys,warnings,pickle,numpy as np,surpyval as sp; print(sp.__file__); res={}
def ask(f):
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always"); v=np.asarray(f(),float)
    return v,[str(a.message)[:75] for a in W if "effective" not in str(a.message)]
for F in("WeibullPH","WeibullAFT","LogNormalAFT","ExponentialPH","WeibullPO","WeibullDistributional"):
  for wt in(0,1):
    r=np.random.default_rng(5); G=12; g=np.repeat(np.arange(G),30); n=len(g); tr=(r.random(n)<.5)*1.; load=r.normal(size=n); x=10*r.weibull(1.5,n)*np.exp(-.3*tr-.2*load+r.normal(0,.3,G)[g]); c=(r.random(n)<.2)*1; w=r.gamma(3,1,n)
    kw={"w":w} if wt else {}
    for d in(0,1,3,5,7,8,9,11):
        if F=="WeibullDistributional" and d>3: continue
        Z=np.column_stack([tr,load]+[(g==G-1-j)*1. for j in range(d)])
        try: m=getattr(sp,F).fit(x,Z,c=c,**kw)
        except Exception as e: print(F,d,type(e).__name__); continue
        s,W=ask(lambda:m.robust_standard_errors(g)); res[F,wt,d]=s; cb,_=ask(lambda:m.cb([5.],Z[:1],robust=True,cluster=g)); res[F,wt,d,"cb"]=cb
        if "u1" in sp.__file__ and wt==0: print(F,"clusters 12 parameters",len(s),"with columns",d,"nan:",[q for q,v in zip(m.parameter_names,s) if np.isnan(v)],W,cb.round(3).tolist() if d in(0,3) else "")
    m=getattr(sp,F).fit(x,Z[:,:2],c=c,**kw); s,W=ask(lambda:m.robust_standard_errors(np.zeros(n))); print("   one cluster",np.isnan(s).all(),W); s,W=ask(lambda:m.robust_standard_errors(g%2)); res[F,wt,"two"]=s; print("   two",s.round(3),W)
    s,W=ask(lambda:m.summary(robust=True,cluster=np.zeros(n))["se(coef)"] if F!="WeibullDistributional" else m.summary(robust=True,cluster=np.zeros(n)).iloc[:,1]); print("   one, summary",np.isnan(s).all(),len(W))
f=sys.argv[1]
if "u0" in sp.__file__: pickle.dump(res,open(f,"wb"))
else:
    o=pickle.load(open(f,"rb")); print("every number given the same to the bit:",all(np.array_equal(np.where(np.isnan(res[k]),o[k],res[k]),o[k],equal_nan=True) for k in o),len(o))
