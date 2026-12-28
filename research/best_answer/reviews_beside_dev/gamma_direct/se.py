import sys,warnings,numpy as np,mpmath as mp,surpyval as sp; sys.path.insert(0,"parts"); from gam import case; import json; warnings.simplefilter("ignore"); mp.mp.dps=60; print(sp.__file__[:22])
def L(a,b,x,c,n): return sum(mp.mpf(float(q))*((a*mp.log(b)-mp.loggamma(a)+(a-1)*mp.log(mp.mpf(float(v)))-b*mp.mpf(float(v))) if s==0 else mp.log(mp.gammainc(a,b*mp.mpf(float(v)),regularized=True))) for v,s,q in zip(x,c,n))
for i in(2741,2954,2766,2017,134):
    X,c,n,kw,R=case(i); f=sp.Gamma.fit(X,c=c,n=n,**kw); a,b=f.params; print(i,R,"c",np.asarray(c).tolist()[:12],"n",None if n is None else n.tolist()[:12],"x",[float(v) for v in np.ravel(X)[:6]],{k:np.ravel(v)[:3] for k,v in kw.items()})
    print("   ",f.optimizer,f.maximum,f.params.tolist(),"cov",np.asarray(getattr(f,"_covariance",None)).tolist())
    try: print("    covariance()",np.asarray(f.covariance()).tolist())
    except Exception as e: print("   ",type(e).__name__,str(e)[:300])
    try: print("    cb",f.param_cb("alpha").tolist())
    except Exception as e: print("   ",type(e).__name__,str(e)[:300])
    if len(c)<=15 and "w" not in kw:
        nn=np.ones(len(c)) if n is None else n; A,B=mp.mpf(a),mp.mpf(b); g=lambda u,v:L(A*mp.exp(u),B*mp.exp(v),X,c,nn); h=mp.mpf(10)**-14
        try:
            H=mp.matrix(2,2); s=[[1,0],[0,1]]
            for p in(0,1):
                for q in(0,1):
                    e=lambda y,z:g(h*(y*s[p][0]+z*s[q][0]),h*(y*s[p][1]+z*s[q][1])); H[p,q]=-(e(1,1)-e(1,-1)-e(-1,1)+e(-1,-1))/(4*h*h)
            C=H**-1; print("    true se",mp.nstr(A*mp.sqrt(C[0,0]),10),mp.nstr(B*mp.sqrt(C[1,1]),10),"slope",mp.nstr((g(h,0)-g(-h,0))/(2*h),4),mp.nstr((g(0,h)-g(0,-h))/(2*h),4))
        except Exception as e: print("    ref",type(e).__name__)
