import warnings; warnings.simplefilter("ignore")
import numpy as np, mpmath as mp, surpyval as sp, sys
from autograd import grad, hessian
sys.argv=["x"]; src=open("e1.py").read(); exec(src[:src.index("for nm,(lf")]); mp.mp.dps=150
print("InverseGaussian, absolute slopes")
lf,lF,v,ends=D["InverseGaussian"]
for end in ends:
    d=sp.InverseGaussian
    def val(p,k=1):
        xs=np.array([end,1.,2.][0 if k else 1:]); t=np.column_stack([np.full(len(xs),-np.inf),np.array([end,9.,9.][0 if k else 1:])])
        return -d._neg_ll_func(sp.SurpyvalData(xs,None,None,t,group_and_sort=False),p[0],p[1],0,0,1.0)
    p=np.array(v); G=grad(val)(p)-grad(lambda q:val(q,0))(p)
    tr=lambda a,b:lf(M(end),M(a),M(b))-lF(M(end),M(a),M(b))
    print(end,G,[float(mp.diff(lambda a:tr(a,v[1]),v[0])),float(mp.diff(lambda b:tr(v[0],b),v[1]))])
z0=.3; phi=np.exp(z0*1.0)
for nm,ends in(("Normal",[-2000.,-1e4]),("LogNormal",[1e-80,1e-250]),("Logistic",[-1e7]),("GumbelLEV",[-20.,-42.,-300.])):
    lf,lF,v,_=D[nm]
    for kind in("PH","AFT","PO"):
        f=getattr(sp,kind)(getattr(sp,nm))
        for end in ends:
            for x in(end,end*1.0001 if end<0 else end/1.0001):
                ow=[]
                def val(q,k):
                    xs=np.array([x,1.,2.][0 if k else 1:]); t=np.column_stack([np.full(len(xs),-np.inf),np.array([end,9.,9.][0 if k else 1:])])
                    dt=sp.SurpyvalData(xs,None,None,t,group_and_sort=False); dt.add_covariates(np.ones((len(xs),1))); return -f.neg_ll(dt,*q)
                q=np.array([v[0],v[1],z0])
                P=mp.exp(M(z0)) if kind=="AFT" else M(1)
                def true(a,b,g):
                    P=mp.exp(M(g)) if kind=="AFT" else M(1); return lf(M(float(x))*P,M(a),M(b))+mp.log(P)-lF(M(float(end))*P,M(a),M(b))
                t=float(true(v[0],v[1],z0))
                try:
                    got=float(val(q,1)-val(q,0)); G=grad(val)(q,1)-grad(val)(q,0)
                    a=[v[0],v[1],z0]; g=[float(mp.diff(lambda u:true(*[u if j==i else a[j] for j in range(3)]),a[i])) for i in range(3)]
                    H=hessian(lambda w:val(w,1))(q)
                    print(f"{nm} {kind} tr={end:g} x/tr-1={x/end-1:.1e} true {t:.8g} got {got:.8g} err {abs(got-t)/max(1,abs(t)):.1e} slopes off by {max(abs(G[i]-g[i])/max(1,abs(g[i])) for i in range(3)):.1e} hessian finite {np.isfinite(H).all()}",flush=True)
                except Exception as e: print(nm,kind,end,repr(e)[:200])
