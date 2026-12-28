import warnings,surpyval as sp; warnings.simplefilter("ignore"); W=sp.Weibull; print(sp.__file__[:22]); kw=dict(x=[4,7,9,12,15.],c=[0,-1,0,1,0],tr=20)
for eps in(1e-7,1e-6,3e-6,1e-5,1e-4):
  for nm in("log_df","log_sf"):
    old=getattr(W,nm); setattr(W,nm,(lambda o:lambda x,*p:o(x,*p)*(1+eps))(old))
    try:
        for l,k in(("solve windows",dict(kw,solve=True)),("solve plain",dict(x=[4,7,9,12,15.],c=[0,0,0,1,0],solve=True)),("default plain",dict(x=[4,7,9,12,15.],c=[0,0,0,1,0]))):
            try: q=W.fit(**k); print(eps,nm,l,q.maximum,q.optimizer,q.maximum_gap)
            except Exception as e: print(eps,nm,l,type(e).__name__,str(e)[:330])
    finally: delattr(W,nm)
