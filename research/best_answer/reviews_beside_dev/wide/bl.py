from ind import *
x,c,tl,tr,Z=data("Beta",0,"running+found","right some")
def f(q,step=False): p=special.expit(q[0]); return nll((lambda t:p*stats.beta.cdf(t,np.exp(q[1]),np.exp(q[2]))),x,c,tl,tr)
r=np.random.default_rng(3); o=sorted((minimize(f,[r.normal()*2,r.normal()*2,r.normal()*2],method="Nelder-Mead",options=dict(maxiter=5000,maxfev=5000)) for _ in range(60)),key=lambda t:t.fun)
print("members",[(round(-m.fun,5),np.exp(m.x[1:]).round(4).tolist(),special.expit(m.x[0]).round(4)) for m in o[:3]])
best=max((-nll(lambda t:np.where(t<a,0.,np.where(t==a,v,w)),x,c,tl,tr),a,v,w) for a in np.r_[1e-4,x,(x[:-1]+x[1:])/2] for w in np.linspace(.02,1,50) for v in [w] ); print("steps",best)
