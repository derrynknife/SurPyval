import surpyval as s,numpy as np,time,warnings,sys; warnings.simplefilter('ignore')
from collections import Counter
from surpyval.univariate.parametric._mixture_peak import *
rng=np.random.default_rng(int(sys.argv[1])); st=Counter(); tm=[0,0]; t0=time.time(); R=[]
while time.time()-t0<45:
    name=str(rng.choice(['Weibull','LogNormal','LogLogistic','Normal','Logistic','Gumbel','GumbelLEV'])); d=getattr(s,name)
    n=int(rng.integers(15,200)); z=rng.random(n)<rng.uniform(.3,.7)
    x=np.where(z,rng.weibull(2,n)*4,20+rng.weibull(3,n)*20*rng.choice([.3,1])); c=np.zeros(n,int)
    if rng.random()<.5:
        u=rng.random(n); c=np.where(u<.2,1,np.where(u<.3,-1,0))
    t=time.time(); 
    try: m=s.MixtureModel(d,2).fit(x,c=c)
    except Exception as e: st[name,type(e).__name__]+=1; continue
    t1=time.time(); r=peak_beside(d,m.data,m.w,m.params); t2=time.time(); tm[0]+=t1-t; tm[1]+=t2-t1
    g=None
    if r: g=-m.neg_ll_of(r.w,r.params)-m.log_likelihood; R.append((r.short_by,r.within,g))
    st[m.maximum,r is not None,better_than_one_law(d,m.data,m.neg_ll())]+=1
    if (r is None)!=(m.maximum!='local maximum'): print(name,n,m.maximum,m.w,m.params.tolist(),r)
for a in sorted(st,key=str): print(a,st[a])
print(tm, np.max(R,0),np.min(R,0))
