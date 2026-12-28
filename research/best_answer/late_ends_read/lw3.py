import warnings,numpy as np,surpyval as sp
warnings.simplefilter("ignore"); inf=np.inf
def f(D,**k):
    try: m=getattr(sp,D).fit(**k); return m.maximum,m.maximum_exists,np.round(m.params,6).tolist(),round(float(m.neg_ll()),6)
    except Exception as e: return type(e).__name__,str(e)[:110]
print("-- ages that are differences of larger numbers: one age, but for rounding")
for base in(0,10,100,1000,1e5):
    a=(base+.1)-base; b=(base+.3)-base
    print(base,"apart %.2g"%(a-.1),*[(D,f(D,xl=[0,a] if a>=.1 else [0,.1],xr=[.1,.2] if a>=.1 else [a,.2])[:2]) for D in("Normal","Gumbel","Weibull","Logistic")],sep="\n   ")
print("-- the same with a far end")
for base in(100,1000):
    a=(base+.1)-base; print(base,*[(D,f(D,xl=[0,a],xr=[.1,1e15])[:2]) for D in("Normal","Gumbel","Weibull")],sep="\n   ")
print("-- epoch: hours since 1970 in ns, bins of 1 ms / 0.1 h with rounding")
t0=1.7e18
for g in(256.,512.,1e6): print(g,f("Normal",xl=[t0-3.6e12,t0+g],xr=[t0,t0+3.6e12])[:2])
print("-- only far ranges / mixtures without an exact age")
for k in(dict(xl=[2,3,4],xr=[1e15]*3),dict(xl=[2,3,0],xr=[1e15,1e15,4]),dict(xl=[0,0,2],xr=[3,1,1e15]),dict(xl=[-1e15,2,1],xr=[2.5,1e15,3])):
    for D in("Weibull","Normal","Gumbel","Gamma","LogNormal","ExpoWeibull"): print(D,k,f(D,**k))
print("-- Gumbel, bad starts with a running unit far out")
x=[2.,3,5,4,9]; c=[0,0,0,0,1]
for i in([2,.01],[2,.0100],[5,.0058],[5,.00571],[0,.001],[-50,.1]):
    for D in("Gumbel","GumbelLEV"): print(D,i,f(D,x=x,c=c,init=i),f(D,x=[2.,3,5,4,-9],c=[0,0,0,0,-1],init=i))
