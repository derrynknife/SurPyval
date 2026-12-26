import copy,warnings,numpy as np,autograd.numpy as anp,surpyval as sp; warnings.simplefilter("always")
r=np.random.default_rng([9620,1]); x=10*r.weibull(1.8,50); c=(r.random(50)<.2).astype(int)
for base in ("Weibull","Gamma","LogNormal","Exponential","Gompertz","LogLogistic","Normal"):
    B=getattr(sp,base); f=.03; H=lambda x,*p:B.Hf(x,*p)+f*x; h=lambda x,*p:B.hf(x,*p)+f
    five=dict(Hf=H,hf=h,sf=lambda x,*p:anp.exp(-H(x,*p)),ff=lambda x,*p:-anp.expm1(-H(x,*p)),df=lambda x,*p:h(x,*p)*anp.exp(-H(x,*p)))
    logs=dict(log_sf=lambda x,*p:-H(x,*p),log_ff=lambda x,*p:anp.log(-anp.expm1(-H(x,*p))),log_hf=lambda x,*p:anp.log(h(x,*p)),log_df=lambda x,*p:anp.log(h(x,*p))-H(x,*p))
    o=[]
    for F in (dict(Hf=H),dict(Hf=H,hf=h),five,{**five,**logs}):
        L=type("L",(type(B),),{k:(lambda v:lambda s,x,*p:v(x,*p))(v) for k,v in F.items()})("Mine")
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try: m=L.fit(x,c=c); q=m.params; true=-np.sum((c==0)*np.log(h(x,*q))-H(x,*q)); o.append((len(F),round(float(m.neg_ll()),4),"its own law there",round(float(true),4),str(m.maximum),len(w)))
            except Exception as e: o.append((len(F),type(e).__name__,str(e)[:80]))
    print(base,"plain",round(float(B.fit(x,c=c).neg_ll()),4),*o,sep="\n   ")
