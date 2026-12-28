import numpy as np,surpyval as sp,warnings,sys; warnings.simplefilter("ignore"); print(sp.__file__)
for N in(100,400,2000,10000):
    r=np.random.default_rng(N); arm=(r.random(N)<.5)*1.; g=r.normal(size=N); one=np.zeros(N); one[0]=1; x=r.weibull(2,N)*10*np.exp(-.3*arm-.2*g); c=(r.random(N)<.3)*1; c[0]=0; w=r.gamma(3,1,N); Z=np.column_stack([arm,g,one])
    out=[]
    for k,z in((0,Z),(1,Z[1:,:2])):
        m=sp.WeibullPH.fit(x[k:],z,c=c[k:],w=w[k:]); a=sp.direct_adjustment(m,0,[0.,1.]); 
        try: d=a.sf_diff([5.],1.,0.)
        except Exception as e: d=str(e)[:80]
        out+= [a.cb([5.],0.).round(5).tolist(), (d if isinstance(d,str) else {q:np.round(np.ravel(v),5).tolist() for q,v in d.items() if q in("lower","upper","se")}), np.round([m.rmst_diff(8.,[[0,.1,0]],[[1,.1,0]])[q] for q in("lower","upper")],4).tolist() if k==0 else ""]
    print(N,"with the lone unit",out[:3],"\n     without it",out[3:5])
    if "u1" in sp.__file__:
        import surpyval.utils.untold as U; o=U.TOUCHES; 
        m=sp.WeibullPH.fit(x,Z,c=c,w=w)
        for t in(.02,.05): U.TOUCHES=t; print("     touches",t,sp.direct_adjustment(m,0,[0.,1.]).cb([5.],0.).round(5).tolist(),np.isnan(m.standard_errors()))
        U.TOUCHES=o
