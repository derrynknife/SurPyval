from lean_defs import *
D=[(2.,0,0.,np.inf,1.),(3.,1,0.,np.inf,2.),(4.,-1,1.,9.,1.),(5.,0,2.,5.,3.),(6.,1,2.,9.,1.),(1.,-1,0.,np.inf,2.),(2.5,0,1.,8.,1.),((0.,3.),2,0.,np.inf,1.),((2.,4.),2,1.,7.,2.),(7.,0,0.,np.inf,1.)]
Z=np.array([0,1,2,0,1,2,1,0,2,1.])[:,None]
def lean(D,Z,sig,k,W):
    R=[onLog(tuple(M(v) for v in np.atleast_1d(x))*2 if np.ndim(x)==0 else tuple(M(v) for v in x),c,M(l),M(h),M(float(w))) for (x,c,l,h,_),w in zip(D,W)]
    print("  legal",all(q[0].legal() for q in R),"says",[q[0].says() for q in R].count(True),"of",len(R))
    return float(lineLik([q[0] for q in R],Z,M(float(sig)),k)-mp.fsum(q[1] for q in R))
g=dict(x=[list(d[0]) if np.ndim(d[0]) else d[0] for d in D],c=[d[1] for d in D],tl=[d[2] for d in D],tr=[d[3] for d in D])
w=np.array([d[4] for d in D])
print("interval from age 0, failure at tr, running at 0 window"); m=sp.LogNormalAFT.fit(**g,Z=Z,n=w.astype(int)); print("  n",lean(D,Z,m.params[1],(m.params[0],-m.params[2:]),w),-m.neg_ll())
W=w*.37; m2=sp.LogNormalAFT.fit(**g,Z=Z,w=W); a=lean(D,Z,m2.params[1],(m2.params[0],-m2.params[2:]),W); print("  weights w: Lean",a,"package",-m2.neg_ll(),"ratio",-m2.neg_ll()/a,m2.maximum)
m3=sp.LogNormal.fit(**g,n=w.astype(int)); print("no covariate",lean(D,np.zeros((10,0)),m3.params[1],(m3.params[0],[]),w),-m3.neg_ll())
x=np.array([5.,6,7,8,9,10,11,12]);z=np.array([0,0,0,1,1,1,2,2.])[:,None]
q=sp.NormalAFT.fit(x,z); mu,s,b=q.params; R=[online((M(v),M(v)),0,BOT,TOP,M(1))[0] for v in x]
print("NormalAFT",q.params,-q.neg_ll(),"Lean with the mean mu*e^(-bz) and one spread",float(mp.fsum(r.logLik(M(mu)*mp.exp(-M(b)*M(float(v[0]))),M(s)) for r,v in zip(R,z))),"spread s*e^(-bz) too",float(mp.fsum(r.logLik(M(mu)*mp.exp(-M(b)*M(float(v[0]))),M(s)*mp.exp(-M(b)*M(float(v[0])))) for r,v in zip(R,z))))
print("full rank only by a row that says nothing:")
for nm,extra in(("found failed at tr",dict(x=[5.],c=[-1],tl=[0.],tr=[5.])),("range is the window",dict(x=[[2.,5.]],c=[2],tl=[2.],tr=[5.]))):
    X=[2.,3,4,6]+extra["x"]; 
    with warnings.catch_warnings(record=True) as w_:
        warnings.simplefilter("always")
        try: v=sp.LogNormalAFT.fit(x=X,c=[0,0,0,0]+extra["c"],Z=np.array([0,0,0,0,1.])[:,None],tl=[0.]*4+extra["tl"],tr=[np.inf]*4+extra["tr"]); print(" ",nm,v.maximum,v.params,[str(i.message)[:120] for i in w_])
        except Exception as e: print(" ",nm,type(e).__name__,str(e)[:160])
