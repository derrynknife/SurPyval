"""SpreadModel.lik and StressLine.lifeLik in numbers beside the package's neg_ll; and K(t) of proven Exponential fits: spread.py"""
import numpy as np, warnings; warnings.simplefilter('ignore'); import surpyval as sp
from scipy.stats import norm
from surpyval.univariate.regression.accelerated_life import _linear_life as LL
log,exp=np.log,np.exp
def add(L,k,z):
    if L in('Weibull','Gumbel'): return z-exp(z) if k==0 else -exp(z) if k==1 else log(-np.expm1(-exp(z)))
    if L=='GumbelLEV': return -z-exp(-z) if k==0 else log(-np.expm1(-exp(-z))) if k==1 else -exp(-z)
    if L in('LogLogistic','Logistic'):
        a,b=-np.logaddexp(0,-z),-np.logaddexp(0,z); return a+b if k==0 else b if k==1 else a
    return norm.logpdf(z) if k==0 else norm.logsf(z) if k==1 else norm.logcdf(z)
LOGY=('Weibull','LogLogistic','LogNormal'); SHAPE=('Weibull','LogLogistic')
worst={}; cnt={}
for q in range(140):
    L=('Weibull','Gumbel','GumbelLEV','LogLogistic','Logistic','LogNormal','Normal')[q%7]; r=np.random.default_rng([291230,q]); N=16; Z=np.round(r.normal(size=(N,1)),2); x=np.round(exp(r.normal(1,.5,N)),3); c=r.choice([0,0,0,1,-1],N); c[:3]=0; n=r.integers(1,4,N)
    F=sp.Distributional(getattr(sp,L)) if hasattr(sp,'Distributional') else None
    try: M=F.fit(x,Z,c=c,n=n)
    except Exception as e: cnt[L+' '+type(e).__name__]=cnt.get(L+' '+type(e).__name__,0)+1; continue
    y=log(x) if L in LOGY else x; f=c==0; diffs=[]
    for _ in range(8):
        p=np.array(M.params)+r.normal(0,.3,len(M.params)); 
        if p[0]<=0 and L in SHAPE: continue
        if p[1]<=0: continue
        g=-float(M.model.neg_ll(M.data,*p)); place=(log(p[0]) if L in SHAPE else p[0])
        got=[]
        for s1 in(1,-1):
            for s2 in(1,-1):
                mu=place+s1*p[2]*Z[:,0]; b=(p[1] if L in SHAPE else 1/p[1])*exp(s2*p[3]*Z[:,0]); got.append(sum(n[i]*((log(b[i]) if c[i]==0 else 0)+add(L,c[i],b[i]*(y[i]-mu[i]))) for i in range(N))-(np.sum(n[f]*y[f]) if L in LOGY else 0))
        diffs.append(np.abs(np.array(got)-g)/(1+abs(g)))
    worst[L]=max(worst.get(L,0),np.nanmin(np.nanmax(np.array(diffs),0)))
print('spread, largest relative difference by law',worst,cnt)
from surpyval import life_models
w=0; neg=tot=0; ex=None; most=0
for q in range(240):
    L=('Weibull','Exponential','LogNormal','Exponential')[q%4]; r=np.random.default_rng([291231,q]); N=int(r.integers(8,20)); S=r.choice([1.,2.,3.,5.],N); S[:2]=1; S[2:4]=5; x=np.round((2+3*S)*r.weibull(1.3,N)+.01,3); c=r.choice([0,0,1,1,-1],N); c[:4]=0
    try: M=sp.AcceleratedLife(getattr(sp,L),life_models.Linear).fit(x,S[:,None],c=c)
    except Exception as e: cnt[L+' '+type(e).__name__]=cnt.get(L+' '+type(e).__name__,0)+1; continue
    p=np.array(M.params,float); d={k:v for k,v in zip(M.parameter_names,p)}
    a0,a1=[float(np.ravel(M.model.life_model.phi(np.array([[s]]),*p[-2:]))[0]) for s in(1.,5.)]
    b=1. if L=='Exponential' else p[1]; b=1/b if L=='LogNormal' else b
    ws=(S-1)/4; A=(1-ws)*a0+ws*a1; y=log(x); f=c==0
    v=np.sum(f)*log(b)+sum(add('Weibull' if L=='Exponential' else L,c[i],b*(y[i]-log(A[i]))) for i in range(N))-np.sum(y[f]); g=-float(M.neg_ll()); w=max(w,abs(v-g)/(1+abs(g)))
    if L=='Exponential':
        line=LL.Line('Exponential_',y,c,np.ones(N),S); 
        if LL.look(line,g).gap is None: continue
        tot+=1; t=np.linspace(.01,.99,99); R,_=line.lives(np.zeros(99),t); _,_,z,s,_,_=line.best(R); K=-np.sum(s*(line.y-R[:,line.level]),1); 
        if K.min()<=0: neg+=1; ex=ex or (q,K.min())
print('stress, largest relative difference',w,cnt,'; Exponential fits proven',tot,'with K <= 0 at some t',neg,ex)
