import numpy as np,autograd.numpy as anp,surpyval as sp,warnings,copy; warnings.simplefilter("ignore")
r=np.random.default_rng([9840,1]); x=9*r.weibull(2,20); c=(r.random(20)<.2).astype(int); E=sp.Exponential
A=dict(Hf=lambda x,l:l*x**2,hf=lambda x,l:2*l*x,sf=lambda x,l:anp.exp(-l*x**2),ff=lambda x,l:-anp.expm1(-l*x**2),df=lambda x,l:2*l*x*anp.exp(-l*x**2),log_sf=lambda x,l:-l*x**2,log_ff=lambda x,l:anp.log(-anp.expm1(-l*x**2)),log_df=lambda x,l:anp.log(2*l*x)-l*x**2,log_hf=lambda x,l:anp.log(2*l*x))
best=np.sum(c==0)/np.sum(x**2); print("its own best",best,"ours",E.fit(x,c=c).params)
for nm,k in (("Hf",("Hf",)),("Hf hf",("Hf","hf")),("five",("Hf","hf","sf","ff","df")),("nine",tuple(A)),("hf",("hf",)),("log_df",("log_df",))):
    for way in ("class","object"):
        if way=="object":
            D=copy.copy(E); [setattr(D,q,A[q]) for q in k]
        else: D=type("Mine",(type(E),),{q:(lambda v:lambda s,x,*p:v(x,*p))(A[q]) for q in k})("Mine")
        try: m=D.fit(x,c=c); b=m.bootstrap(3,random_state=1).params.ravel().round(5); print(nm,way,m.params,m.maximum,"right" if abs(m.params[0]/best-1)<1e-4 else "WRONG","cb",np.round(m.cb([5.]),4).tolist(),"lr",np.round(m.cb([5.],method="lr"),4).tolist(),"mean",round(float(m.mean()),4),"true",round(float(.5*np.sqrt(np.pi/m.params[0])),4),b)
        except Exception as e: print(nm,way,type(e).__name__,str(e)[:110])
