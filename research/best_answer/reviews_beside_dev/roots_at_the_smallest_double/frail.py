"""Bounds of models whose frailty variance, a nuisance, can go to 0 on the way: frail.py OUT PART OF N"""
import sys,json,time,warnings,numpy as np,surpyval as sp; from surpyval.recurrent import *
out,P,Q,N=open(sys.argv[1],'w'),*map(int,sys.argv[2:5])
for j in range(P,N,Q):
    r=np.random.default_rng([281228,105,j]); G=int(r.integers(5,14)); th=[.15,.4,.8,.05][j%4]; kind=j%5; Z=[];x=[];c=[];g=[]
    for a in range(G):
        u=r.gamma(1/th,th)
        for _ in range(int(r.integers(2,6))): z=r.normal(); t=10*(-np.log(r.uniform())/(u*np.exp(.5*z)))**(1/1.5); C=r.uniform(4,30); x.append(min(t,C)); c.append(int(t>C)); Z.append([z]); g.append(a)
    if kind==0: f=lambda:sp.WeibullFrailty.fit(x,Z=np.array(Z),c=c,groups=g)
    elif kind==1: f=lambda:sp.Frailty(sp.LogNormal).fit(x,Z=np.array(Z),c=c,groups=g)
    else:
        fam=("gamma","lognormal","inverse_gaussian")[kind-2]; X=[];I=[];Cc=[]
        for a in range(G):
            u=r.gamma(1/th,th); end=r.uniform(20,60); m=min(r.poisson(u*(end/12)**1.2),30); X+=[*np.sort(end*r.uniform(size=m)**(1/1.2)),end]; I+=[a]*(m+1); Cc+=[0]*m+[1]
        D=[CrowAMSAA,Duane,CoxLewis][j%3]; f=lambda:D.fit(X,i=I,c=Cc,frailty=fam)
    R=dict(j=j,D=['WF','LNF','gamma','logn','ig'][kind],kw={},bd='two-sided')
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        try: M=f()
        except Exception as e: R["fit"]=repr(e)[:150]; print(json.dumps(R),file=out,flush=True); continue
        R["p"]=np.asarray(M._p() if hasattr(M,'_p') else M.params,float).tolist(); v={};T={}
        for k in list(getattr(M,'parameter_names',None) or M.param_names):
            t=time.process_time()
            try: v[k]=np.asarray(M.param_cb(k,alpha_ci=[.05,.2,.01][j%3],method="lr"),float).ravel().tolist()
            except Exception as e: v[k]=repr(e)[:120]
            T[k]=round(time.process_time()-t,2)
        R["v"]=v;R["t"]=T
    R["w"]=[str(q.message)[:300] for q in W]; print(json.dumps(R),file=out,flush=True)
