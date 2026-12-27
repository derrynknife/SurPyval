"""Does the stop along a ridge end a fit that has an ordinary peak? Data from very flat laws, with the stop and with none (seeds fixed)."""
import sys,json,time,numpy as np,surpyval as sp,warnings
from surpyval.univariate.competing_risks.parametric import _interval_likelihood as I
exec(compile(open("il_traced.py").read(),I.__file__,"exec"),I.__dict__)
from surpyval import ParametricCompetingRisks as PCR
flags=[]; real=I._search
def noted(data,init,below=np.nan):
    r=real(data,init,below); flags.append((any(q.by_log for q in data.rows), None if r is None else (r.maximum,r.neg_ll))); return r
I._search=noted
stops=[0]; out=[]; G=I.RIDGE_GAIN; S=I.RIDGE_STEP
for s in [int(v) for v in sys.argv[1].split(',')]:
    r=np.random.default_rng([2395,s]); law=["Weibull","LogNormal","LogLogistic","Gamma"][s%4]; law2=["Weibull","LogNormal","LogLogistic","Gamma"][s//4%4] if s%3 else law
    sh=10**r.uniform(-3,-.8); ages=np.array([0,1,2,5,10,30,100.])*10**r.uniform(-1,1); N=int(10**r.uniform(1,4.5))
    from scipy.stats import norm
    def F(l,k,share,t):   # chance by age t, `share` of it by the last age
        z=k*np.log(np.maximum(t,1e-300)/ages[-1])
        if l=="LogNormal": return np.where(t>0,norm.cdf(norm.ppf(share)+z),0)
        H=-np.log1p(-share); return np.where(t>0,-np.expm1(-H*np.exp(z)),0) if l!="LogLogistic" else np.where(t>0,1/(1+(1-share)/share*np.exp(-z)),0)
    A=F(law,sh,r.uniform(.2,.8),ages); B=F(law2,sh*10**r.uniform(-.7,.7),r.uniform(.2,.8),ages)
    Sa=(1-A),(1-B); pa=np.diff(A)*(Sa[1][:-1]+Sa[1][1:])/2; pb=np.diff(B)*(Sa[0][:-1]+Sa[0][1:])/2; p=np.r_[pa,pb]; p=np.r_[p,max(1-p.sum(),0)]; m=r.multinomial(N,p/p.sum()); k=len(ages)-1
    x=[[ages[i],ages[i+1]] for i in range(k)]*2+[[ages[-1]]*2]; e=["a"]*k+["b"]*k+[None]; c=[2]*(2*k)+[1]; keep=m>0; x=np.array(x)[keep]; e=np.array(e,dtype=object)[keep]; c=np.array(c)[keep]; n=m[keep]
    if len(set(e)-{None})<2: continue
    print('== seed',s,law,law2,'n',N,'rows',[(q,int(w),z) for q,w,z in zip(np.round(x,4).tolist(),n,e)]); row=[s,law,law2,round(sh,4),N]
    for on in (1,):
        I.RIDGE_GAIN=G if on else -np.inf; I.RIDGE_STEP=S if on else np.inf; flags.clear(); t=time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try: q=PCR.fit(x,e,c=c,n=n,dist={"a":getattr(sp,law),"b":getattr(sp,law2)}); a=[q.maximum,float(q.neg_ll()),[np.asarray(v.params).tolist() for v in q.models.values()],any(f[0] for f in flags),len(flags)]
            except Exception as err: a=["raised",type(err).__name__+str(err)[:60],[],False,0]
        row.append(a+[round(time.time()-t,2)])
    print('   ',row[5][:3])

