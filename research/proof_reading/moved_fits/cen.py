import copy
exec(open(__file__.replace("cen.py","spike.py")).read().split("for a,q,s in")[0])
for a,q,s in (("Weibull",1,68),("Gumbel",2,86)):
    x,Z,c=data(q,s); m=Fs[a].fit(x,Z,c=c,center=True); t=m.maximum_check(); m0=Fs[a].fit(x,Z,c=c)
    Zc=Z-np.ravel(m.center); mc=Fs[a].fit(x,Zc,c=c)
    print(a,"centred nll",m.neg_ll(),"by",t.by,"really",mc.neg_ll()-mc.model.neg_ll(mc.data,*t.params))
r=np.random.default_rng([78,2,101]); 
def of(part,s,n0,n1):
    r=np.random.default_rng([78,part,s]); n=int(r.integers(n0,n1)); Z=r.normal(size=(n,1)); x=np.exp(1+.4*Z[:,0]+.5*np.exp(.2*Z[:,0])*r.normal(size=n))+.01; c=(r.random(n)<.2).astype(int); c[:3]=0
    return x.round(1)+.1,Z.round(1),c
for a,s in (("Weibull",101),("Gumbel",106)):
    x,Z,c=of(2,s,20,41)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); m=Fs[a].fit(x,Z,c=c)
    t=m.maximum_check(); i=Fs[a].fit(x,Z,c=c,init=t.params); print(a,s,m.params.round(3),m.maximum,str(w[0].message)[:150],"| other",np.round(t.params,3),"| from init",i.maximum,i.params.round(3),i.neg_ll()-m.neg_ll())
