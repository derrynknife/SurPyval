import numpy as np,surpyval as sp,warnings; print(sp.__file__)
def ask(l,f):
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        try: v=f()
        except Exception as e: v=type(e).__name__+": "+str(e)[:100]
    print("  ",l,v,[str(a.message)[:90] for a in W if "effective" not in str(a.message)])
r=np.random.default_rng(4); N=200; x=r.weibull(2,N)*10; c=(r.random(N)<.3)*1; w=r.gamma(3,1,N); g=r.normal(size=N); s=r.integers(0,3,N); c[:2]=0
Z=np.column_stack([g,np.eye(3)[s][:,1:],np.zeros(N)]); Z[0,1:]=[0,0,1]
m=sp.WeibullPH.fit(x,Z,c=c,w=w); A=[[.3,1,0,0]]; B=[[.3,0,0,1.]]
for l,z in(("other",A),("that",B)):
    for u in("fit",None):
        ask("forecast "+l,lambda:(lambda q:np.round([q.expected,*np.ravel(q.interval() if callable(getattr(q,"interval",None)) else [q.lower,q.upper])],3))(sp.forecast(m,[4.]*20,[3.],Z=np.repeat(z,20,0),uncertainty=u,random_state=1)))
    ask("function "+l,lambda:m.at(z).cb([5.]) if hasattr(m.at(z),"cb") else "none"); ask("bootstrap "+l,lambda:np.round(m.cb([5.],z,method="bootstrap",n_boot=40,random_state=1),3))
    ask("tvc "+l,lambda:np.round(m.cb_tvc([5.],np.repeat(z,2,0),[0.,2.]),4)); ask("robust "+l,lambda:m.cb([5.],z,robust=True).round(4)); ask("cluster "+l,lambda:m.cb([5.],z,robust=True,cluster=np.arange(N)//4).round(4)); ask("life quantile "+l,lambda:m.quantile_cb([.1,.9],z,method="wald").round(3))
ask("robust se",lambda:m.robust_standard_errors().round(4)); ask("param robust",lambda:m.param_cb("coef_3",robust=True)); ask("p",lambda:m.robust_p_values()); ask("lr test",lambda:m.likelihood_ratio_test()); ask("summary robust",lambda:m.summary(robust=True)["se(coef)"].round(3).tolist())
ask("json",lambda:sp.from_dict(m.to_dict()).summary()["p"].round(3).tolist())
from surpyval import AcceleratedLife
ask("PH fixed",lambda:sp.WeibullPH.fit(x,Z,c=c,w=w,fixed={"beta":2.}).standard_errors().round(3)); 
M=sp.WeibullAFT.fit(x,np.where(np.arange(N)==0,3.,1.)[:,None],c=c,w=w); ask("two stresses, one unit at one",lambda:(M.standard_errors(),M.quantile_cb(.5,[[1.]]),M.quantile_cb(.5,[[3.]])))
