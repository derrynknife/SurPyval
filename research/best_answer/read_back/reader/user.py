import warnings,json,copy,pickle,numpy as np,surpyval as sp; warnings.simplefilter("ignore"); X=np.array([4.,7,9,12,15,18.5,21,26])
def says(m):
    try: c=m.maximum_check(); return c.status,c.theorem[:50],c.exists_theorem,c.why[:70]
    except Exception as e: return type(e).__name__,str(e)[:120]
W=type(sp.Weibull)
class Mine(W):
    def log_df(self,x,*p): return super().log_df(x,*p)
for nm in("Mine","Weibull"):
    try:
        u=copy.copy(sp.Weibull); u.__class__=Mine; u.name=nm; m=u.fit(X); print("user class named",nm,m.maximum,says(m))
        d=json.loads(json.dumps(m.to_dict(with_data=True))); print("   saved as",d["distribution"],d.get("found")); 
        try: print("   read back",says(sp.from_dict(d)))
        except Exception as e: print("   read back",type(e).__name__,str(e)[:150])
    except Exception as e: print(nm,type(e).__name__,str(e)[:200])
o=W.log_df
for nm,how in(("log_df","MLE"),("ff","MPS")):
    m=sp.Weibull.fit(X,how=how); d=m.to_dict(with_data=True); f=getattr(W,nm); setattr(W,nm,lambda self,x,*p,_f=f:_f(self,x,*p)); print("law changed after the fit:",nm,"fit",says(m),"read",says(sp.from_dict(d)))
    m2=sp.Weibull.fit(X,how=how); d2=m2.to_dict(with_data=True); print("   fitted with the changed law:",says(m2),"read",says(sp.from_dict(d2))); setattr(W,nm,f); print("   read back in a session with the package's own law:",says(sp.from_dict(d2)))
d=sp.Gamma.fit(X).to_dict(with_data=True)
for f in({},None,{"settled":True},"direct",[1],{"optimizer":None},{"optimizer":"direct","mismatch":"x"},7):
    e=dict(d,found=f)
    try: q=sp.from_dict(e); print("found =",f,says(q))
    except Exception as x: print("found =",f,"ERR",type(x).__name__,str(x)[:100])
e=dict(d,params=[3.,.5]); print("parameters changed by hand",says(sp.from_dict(e)))
