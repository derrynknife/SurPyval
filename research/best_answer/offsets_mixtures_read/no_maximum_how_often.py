import warnings,sys,collections,numpy as np,surpyval as sp
warnings.simplefilter('ignore'); C=collections.Counter()
rng=np.random.default_rng(801)
for i in range(70):   # a share that fails, watched to an age well beyond, the rest running
    n=40; fails=rng.random(n)<rng.uniform(.3,.8); x=np.where(fails,rng.exponential(5,n),1e9); end=rng.choice([20,40.,100.]); c=(x>end).astype(int); x=np.minimum(x,end)
    f=[sp.Exponential,sp.Rayleigh,sp.Geometric][i%3]; x=np.ceil(x) if f is sp.Geometric else x
    try: z=sp.MixtureModel.fit(x,c=c,dist=f,m=2)
    except Exception as e: C['err']+=1; continue
    p=z.params.ravel(); r={'Exponential':lambda p:p,'Geometric':lambda p:p,'Rayleigh':lambda s:.5/s**2}[f.name](p); C[f.name,z.maximum,'a part never fails (rate x end < 1e-6)' if (r*(end**2 if f is sp.Rayleigh else end)).min()<1e-6 else 'ordinary']+=1
for k,v in sorted(C.items(),key=str): print('  ',v,k)
z=sp.MixtureModel.fit([1,2,3,4,5,6]+[100]*10,c=[0]*6+[1]*10,dist=sp.Exponential,m=2)
try: print('cb',z.cb([3.,50.]).tolist())
except Exception as e: print('cb',type(e).__name__,str(e)[:150])
if hasattr(sp.MixtureModel,'_is_proven'):
    from surpyval.univariate.parametric._mixture_peak import better_than_one_law
    n=T=0; ex=None
    for i in range(300):
        f=[sp.Normal,sp.LogNormal][i%2]; y=rng.weibull(2,int(rng.integers(5,60)))*9+1; one=f.fit(y); z=sp.MixtureModel(f,2); z.data=sp.SurpyvalData(y); z._truncated=False
        w=rng.random(); p=np.asarray(one.params,float); L=float(z.neg_ll_of(np.array([w,1-w]),np.array([p,p]))); T+=1
        if better_than_one_law(f,z.data,L): n+=1; ex=(f.name,L-one.neg_ll(),one.maximum_gap)
    print('two equal parts said better than the one law they are:',n,'of',T,ex)
