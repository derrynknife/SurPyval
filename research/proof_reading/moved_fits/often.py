import sys,json,warnings,numpy as np,surpyval as sp
from autograd import grad,hessian
part,N,n0,n1,out,real=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[5],int(sys.argv[6]); O=[]
Fs={"Gumbel":sp.GumbelDistributional,"Weibull":sp.WeibullDistributional,"LogNormal":sp.LogNormalDistributional,"Normal":sp.NormalDistributional,"Logistic":sp.LogisticDistributional}
for s in range(N):
    r=np.random.default_rng([78,part,s]); n=int(r.integers(n0,n1)); Z=r.normal(size=(n,1)); 
    x=np.exp(1+.4*Z[:,0]+.5*np.exp(.2*Z[:,0])*r.normal(size=n))+.01; c=(r.random(n)<.2).astype(int); c[:3]=0
    if not real: x=x.round(1)+.1; Z=Z.round(1)
    for a,F in Fs.items():
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try: m=F.fit(x,Z,c=c)
            except Exception as e: O.append([a,s,n,type(e).__name__]); continue
        p=np.ravel(m.params).astype(float); sc=np.maximum(np.abs(p),1e-3); f=lambda u: m.model.neg_ll(m.data,*(p+u*sc))
        with np.errstate(all="ignore"):
            g=grad(f)(np.zeros(4)); H=hessian(f)(np.zeros(4)); ok=bool(np.all(np.isfinite(H)) and np.linalg.eigvalsh(H)[0]>0 and g@np.linalg.solve(H,g)/2<1e-4)
        q=p[3]*Z[c==0,0]; O.append([a,s,n,m.maximum,float(m.neg_ll()),ok,float((q.max()-q.min())/np.log(10)),len(w)])
json.dump(O,open(out,"w"))
