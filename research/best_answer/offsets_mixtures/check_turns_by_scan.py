# turns() against a dense independent scan of the profile (own likelihood, scipy)
import surpyval as s,numpy as np,time,warnings,sys; warnings.simplefilter('ignore')
from scipy import stats
from scipy.optimize import minimize
from surpyval.univariate.parametric.fitters import offset_profile as op
rng=np.random.default_rng(int(sys.argv[1])); t0=time.time(); st={}; bad=0
def negll(name,a,b,x,c,g):
    w=x-g; k=(c==0)|(w>0); w=w[k]; cc=c[k]; 
    d={'Weibull':stats.gumbel_l,'LogNormal':stats.norm,'LogLogistic':stats.logistic}[name]
    y=np.log(w); z=a+b*y
    return -(np.sum((np.log(b)+d.logpdf(z)-y)[cc==0])+np.sum(d.logsf(z)[cc==1])+np.sum(d.logcdf(z)[cc==-1]))
def P(name,x,c,g,u):
    # moments start in standard form
    y=np.log(np.maximum(x-g,1e-300))[c==0]; m,sd=y.mean(),y.std()+1e-9
    f=lambda v: negll(name,v[0]-m*np.exp(v[1])/sd,np.exp(v[1])/sd,x,c,g)
    r=minimize(f,u,method='BFGS',options=dict(gtol=1e-9)); r=minimize(f,r.x,method='Nelder-Mead',options=dict(xatol=1e-9,fatol=1e-12)) if not r.success else r
    return -r.fun,r.x
while time.time()-t0<50:
    n=int(rng.integers(4,40)); x=rng.weibull(rng.choice([1.2,2,3.5]),n)*10+3
    if rng.random()<.3: x=np.round(x)
    u=rng.random(n); mode=rng.integers(3); c=np.where(u<[0,.4,.3][mode],1,0); 
    if mode==2: c=np.where(u>.85,-1,c)
    if not (c==0).sum()>2: continue
    f=x[c==0].min(); c=np.where((c==-1)&(x<=f),0,c); f=x[c==0].min()
    name=str(rng.choice(['Weibull','LogNormal','LogLogistic'])); d=getattr(s,name)
    t=time.time(); r=op.turns(d,s.SurpyvalData(x,c=c)); t=time.time()-t
    early=bool(np.any((c==1)&(x<f))); k=(name,int(mode),early,r is None); st.setdefault(k,[0,0.]); st[k][0]+=1; st[k][1]+=t
    if r is None: continue
    sg=[q[2] for q in r]
    # scan
    D=np.ptp(x); gaps=np.exp(np.linspace(np.log(300*D),np.log(1e-3*D),60)); vals=[];uu=np.zeros(2)
    for h in gaps:
        v,uu=P(name,x,c,f-h,uu); vals.append(v)
    dv=np.diff(vals)
    for i in range(len(dv)):
        # cells wholly containing the pair must agree with a monotone sign
        s_=[q[2] for q in r if q[1]<=gaps[i]*(1+1e-9) and q[0]>=gaps[i+1]*(1-1e-9)]
        if s_ and all(q==1 for q in s_) and dv[i]<-1e-6 or s_ and all(q==-1 for q in s_) and dv[i]>1e-6:
            bad+=1; print('BAD',name,mode,early,gaps[i],gaps[i+1],dv[i],x.tolist(),c.tolist()); break
for k in sorted(st): print(k,st[k][0],round(st[k][1]/st[k][0],3))
print('bad',bad)
