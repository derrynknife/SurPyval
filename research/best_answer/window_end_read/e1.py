# Failures at, or before, the end of their own window, far out: log f(x) - log F(tr), against mpmath (60 digits).
import warnings; warnings.simplefilter("ignore")
import numpy as np, mpmath as mp, surpyval as sp
from autograd import grad
mp.mp.dps=60; M=mp.mpf
def ncdf(z): return mp.erfc(-z/mp.sqrt(2))/2 if z>-200 else mp.exp(-z*z/2)/(-z*mp.sqrt(2*mp.pi))*mp.hyp2f0(1,M(1)/2,-2/z**2) if 0 else mp.erfc(-z/mp.sqrt(2))/2
def lognpdf(z): return -z*z/2-mp.log(2*mp.pi)/2
D={
 "GumbelLEV":(lambda x,m,s:(-(x-m)/s-mp.exp(-(x-m)/s)-mp.log(s)),lambda x,m,s:-mp.exp(-(x-m)/s),(0.3,1.2),[-15.,-20.,-42.,-300.]),
 "Normal":(lambda x,m,s:lognpdf((x-m)/s)-mp.log(s),lambda x,m,s:mp.log(ncdf((x-m)/s)),(0.3,1.2),[-1500.,-2000.,-1e4,-1e6]),
 "LogNormal":(lambda x,m,s:lognpdf((mp.log(x)-m)/s)-mp.log(s*x),lambda x,m,s:mp.log(ncdf((mp.log(x)-m)/s)),(0.3,0.05),[1e-40,1e-80,1e-250]),
 "InverseGaussian":(lambda x,m,l:mp.log(l/(2*mp.pi*x**3))/2-l*(x-m)**2/(2*m*m*x),lambda x,m,l:mp.log(ncdf(mp.sqrt(l/x)*(x/m-1))+mp.exp(2*l/m)*ncdf(-mp.sqrt(l/x)*(x/m+1))),(2.,1.5),[7e-7,1e-8,1e-10,1e-12]),
 "Logistic":(lambda x,m,s:-(x-m)/s-mp.log(s)-2*mp.log(1+mp.exp(-(x-m)/s)),lambda x,m,s:-mp.log(1+mp.exp(-(x-m)/s)),(0.3,1.2),[-1e5,-1e7]),
}
for nm,(lf,lF,v,ends) in D.items():
    d=getattr(sp,nm); assert len(d.parameter_names)==2,(d.parameter_names)
    for end in ends:
        for x in(end,np.nextafter(end,-np.inf if end<0 else 0),end*(1+1e-6) if end<0 else end*(1-1e-6),end*1.5 if end<0 else end/1.5):
            def val(p,k=1):
                xs=np.array([x,1.,2.][0 if k else 1:]); t=np.column_stack([np.full(len(xs),-np.inf),np.array([end,9.,9.][0 if k else 1:])])
                return -d._neg_ll_func(sp.SurpyvalData(xs,None,None,t,group_and_sort=False),p[0],p[1],0,0,1.0)
            def true(a,b): return lf(M(float(x)),M(a),M(b))-lF(M(float(end)),M(a),M(b))
            t=true(*v); g=[mp.diff(lambda a:true(a,v[1]),v[0]),mp.diff(lambda b:true(v[0],b),v[1])]
            p=np.array(v)
            try: got=float(val(p)-val(p,0)); G=grad(val)(p)-grad(lambda q:val(q,0))(p)
            except Exception as e: got=repr(e)[:60]; G=[np.nan]*2
            e=abs(got-float(t))/max(1,abs(float(t))) if not isinstance(got,str) else got
            print(f"{nm:16s} tr={end:9.3g} x/tr-1={x/end-1:9.2g} logF={float(lF(M(end),M(v[0]),M(v[1]))):10.3g} true {float(t):13.6g} err {e if isinstance(e,str) else format(e,'8.1e')} grad err {max(abs(G[i]-float(g[i]))/max(1e-300,abs(float(g[i]))) for i in(0,1)):8.1e}",flush=True)
