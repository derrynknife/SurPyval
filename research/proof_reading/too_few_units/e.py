import numpy as np,surpyval as sp,warnings,sys,pickle,collections; print(sp.__file__)
def ask(f):
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always"); v=f()
    return v,[str(x.message).split(" too small")[0] for x in W if "no standard" in str(x.message)]
r=np.random.default_rng(4); N=400; x=r.weibull(2,N)*10; c=(r.random(N)<.3)*1; c[0]=0; w=r.gamma(3,1,N); g=r.normal(size=N)
one=np.zeros(N); one[0]=1; s=r.integers(0,4,N); s2=r.integers(1,4,N); s2[0]=0; two=one.copy(); two[1]=1; one2=np.zeros(N); one2[1]=1; c[1]=0
D={"own":np.column_stack([g,np.eye(4)[s][:,1:],one]),"reference":np.column_stack([g,np.eye(4)[s2][:,1:]]),"two of a group":np.column_stack([g,two]),"two groups of one":np.column_stack([g+7,one,one2]),"plain":np.column_stack([g,np.eye(4)[s][:,1:]]),"by 1e4":np.column_stack([g*1e4,one]),"far":np.column_stack([g+300,one])}
res={}
for F in("WeibullPH","WeibullAFT","LogNormalAFT","WeibullPO","ExponentialPH","LogisticAFT","NormalPO","WeibullDistributional"):
    for l,Z in D.items():
        try:
            m=getattr(sp,F).fit(x,Z,c=c,w=w); cov,q=ask(m.covariance); res[F,l]=cov
            if "u1" in sp.__file__: print(F,"|",l,"|",m._names_untold() if hasattr(m,"_names_untold") else "")
        except Exception as e: print(F,l,type(e).__name__,str(e)[:90])
m=sp.WeibullPH.fit(x,D["own"],c=c,w=w)
if "u1" in sp.__file__:
    for l,f in(("summary",m.summary),("cb",lambda:m.cb([5.],D["own"][1])),("param_cb",lambda:m.param_cb("coef_0")),("se",m.standard_errors),("repr",lambda:repr(m)),("quantile",lambda:m.quantile_cb(.5,D["own"][1])),("center",lambda:sp.WeibullPH.fit(x,D["own"],c=c,w=w,center=True).standard_errors()),("fixed",lambda:sp.WeibullPH.fit(x,D["own"],c=c,w=w,fixed={"coef_0":0.}).standard_errors())): print(l,ask(f)[1])
    print(ask(lambda:sp.WeibullPH.fit(x,D["own"],c=c,w=w).summary())[0].to_string()); print([y for y in repr(m).split("\n") if "small" in y or "few" in y or "Weights" in y])
# random fits: bits as before, and what is named
n=collections.Counter(); q=np.random.default_rng(12)
for i in range(300):
    k=int(q.choice([5,8,20,60])); xx=q.weibull(2,k)*10+.5; cc=(q.random(k)<.3)*1; cc[:2]=0; ww=np.exp(q.normal(0,q.choice([.3,1,2]),k)); G=q.integers(0,3,k); Z=np.column_stack([q.normal(size=k),np.eye(3)[G][:,1:]]); F=str(q.choice(["WeibullPH","WeibullAFT","LogNormalAFT","ExponentialPH"]))
    try: M=getattr(sp,F).fit(xx,Z,c=cc,w=ww); C,u=ask(M.covariance)
    except Exception as e: continue
    res[i]=C
    if "u1" in sp.__file__:
        size=[int(np.sum((G==j))) for j in range(3)]; fails=[int(np.sum((G==j)&(cc==0))) for j in range(3)]; alone=1 in size
        n["named" if (M._names_untold() if hasattr(M,"_names_untold") else ()) else ("nan" if np.isnan(C).all() else "not named"),"a group of one" if alone else "none of one"]+=1
        if bool((M._names_untold() if hasattr(M,"_names_untold") else ()))!=alone and not np.isnan(C).any(): print(i,F,k,size,fails,(M._names_untold() if hasattr(M,"_names_untold") else ()))
print(dict(n)); f=sys.argv[1]
if "u0" in sp.__file__: pickle.dump(res,open(f,"wb"))
else:
    old=pickle.load(open(f,"rb")); print("covariances",len(old),"same to the bit",sum(np.array_equal(old[k],res[k],equal_nan=True) for k in old),"now nan",sum(np.isnan(res[k]).all() and not np.isnan(old[k]).all() for k in old))
if "u1" in sp.__file__:
    d=sum(np.isnan(res[k]).any() and not np.isnan(res[k]).all() and not np.isnan(old[k]).any() for k in old); e=sum(np.array_equal(np.where(np.isnan(res[k]),old[k],res[k]),old[k],equal_nan=True) for k in old); print("nan in part",d,"rest the same to the bit",e,"of",len(old))
