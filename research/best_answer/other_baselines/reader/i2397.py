import autograd.numpy as anp,numpy as np,surpyval as sp,time,warnings
def ratio(Z,*params): return anp.exp(anp.dot(Z,anp.array(params)))
for s in (209,1,2,3,4,5):
    rng=np.random.default_rng(s); z=np.arange(100)%2; x=np.round(10*rng.weibull(1.5,100),2)+.1; c=np.where(z==0,1,0)
    f=sp.ProportionalHazardsFitter("limited",sp.Exponential,ratio,"mine",phi_bounds=((-40,40),),phi_param_map={"beta_0":0},phi_init=lambda Z:np.zeros(1))
    t=time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); m=f.fit(x,Z=z.reshape(-1,1).astype(float),c=c)
    print(s,m.maximum,m.params,round(-m.neg_ll(),8),"%.1f s"%(time.time()-t),[str(q.message)[:150] for q in w])
lim=np.sum(c==0); print("best of the group that failed alone",lim*np.log(lim/x[z==1].sum())-lim)
