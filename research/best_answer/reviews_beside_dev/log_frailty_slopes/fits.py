"""Likelihood-ratio bounds of JointFrailty and of the log-normal frailty: fits.py OUT joint|logn PART OF N"""
import sys,time,pickle,warnings,numpy as np
from surpyval.recurrent import *
from surpyval.recurrent import JointFrailty
out,what,P,Q,N=sys.argv[1],sys.argv[2],*map(int,sys.argv[3:6]); R=[]
def joint(j):
    r=np.random.default_rng([281228,101,j]); n=int(r.choice([12,25,40])); th=[.4,0.,1.2,.05][j%4]; al=float(r.choice([1,0,-1,2])); fam=("gamma","lognormal")[(j//4)%2]; ts=("calendar","gap")[j%3==2]; late=j%3==1; unit=float([1,1,1e-4,1e4][(j//3)%4]); zf=float([0,0,1000][j%3]) if j%5==4 else 0.
    x=[];i=[];c=[];t=[];tl=[];Z=[]; cov=j%5 in(3,4)
    for k in range(n):
        z=r.normal(); u=(r.gamma(1/th,th) if fam=="gamma" else np.exp(np.sqrt(th)*r.normal())) if th else 1.; e=.4*z if cov else 0
        T=18*(-np.log(r.uniform())/(u**al*np.exp(e)))**(1/1.6); C=r.uniform(8,25); s=r.uniform(0,6) if late else 0.
        end=max(min(T,C),s+.5); m=min(r.poisson(u*np.exp(e)*((end/6)**1.2-(s/6)**1.2)),25); a=np.sort(6*((s/6)**1.2+r.uniform(size=m)*((end/6)**1.2-(s/6)**1.2))**(1/1.2))
        if j%7==6: a=np.unique(np.clip(np.ceil(a*2)/2,None,end*.999)); m=a.size
        x+=[*a,end]; i+=[k]*(m+1); c+=[0]*m+[1]; t+=[False]*m+[bool(T<=C)]; tl+=[s]*(m+1); Z+=[[z+zf]]*(m+1)
    kw=dict(x=np.array(x)*unit,i=i,c=c,terminal=t,family=fam,time_scale=ts)
    if late: kw["tl"]=np.array(tl)*unit
    if cov: kw["Z"]=np.array(Z)
    if j%11==10 and ts=="calendar": kw["baseline"]=SplineNHPP(knots=1)
    return (lambda:JointFrailty.fit(**kw)),(j,n,th,al,fam,ts,late,unit,cov,zf)
def logn(j):
    r=np.random.default_rng([281228,102,j]); n=int(r.choice([6,15,30])); th=[.4,0.,1.5,.02][j%4]; late=j%3==1; unit=float([1,1,1e-4,1e4][(j//3)%4]); cov=j%2; d=[CrowAMSAA,Duane,CoxLewis][int(r.integers(3))]; x=[];i=[];c=[];tl=[];Z=[]
    if d is CoxLewis: unit=1.
    for k in range(n):
        z=r.normal(); u=np.exp(np.sqrt(th)*r.normal())*np.exp(.4*z*cov); s=r.uniform(0,15) if late else 0.; end=s+r.uniform(15,60); f=lambda v:(v/12)**1.2; m=min(r.poisson(u*(f(end)-f(s))),40); a=np.sort(12*(f(s)+r.uniform(size=m)*(f(end)-f(s)))**(1/1.2))
        x+=[*a,end]; i+=[k]*(m+1); c+=[0]*m+[1]; tl+=[s]*(m+1); Z+=[[z]]*(m+1)
    kw=dict(x=np.array(x)*unit,i=i,c=c,frailty="lognormal")
    if late: kw["tl"]=np.array(tl)*unit
    if cov: return (lambda:ProportionalIntensityNHPP.fit(Z=np.array(Z),baseline=d,**kw)),(j,n,th,d.name,late,unit,cov)
    return (lambda:d.fit(**kw)),(j,n,th,d.name,late,unit,cov)
if __name__=="__main__":
  for j in range(P,N,Q):
    f,d=dict(joint=joint,logn=logn)[what](j); row=dict(j=j,d=d)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always'); t0=time.process_time()
        try:
            m=f(); row['fit']=(np.asarray(m._p() if hasattr(m,'_p') else m._params,float).tolist(),float(m.neg_ll()),m.maximum); row['tf']=time.process_time()-t0; row['b']={}; row['t']={}
            for k in m.parameter_names:
                t0=time.process_time()
                try: row['b'][k]=np.asarray(m.param_cb(k,method='lr'),float).tolist()
                except Exception as q: row['b'][k]=repr(q)[:200]
                row['t'][k]=time.process_time()-t0
        except Exception as q: row['fit']=repr(q)[:300]
    row['w']=[str(a.message)[:400] for a in w]; R.append(row); pickle.dump(R,open(out,'wb')); print(j,d,round(sum(row.get('t',{}).values()),1),str(row['fit'])[:120],flush=True)
