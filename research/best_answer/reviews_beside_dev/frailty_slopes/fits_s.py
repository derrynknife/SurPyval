"""Fits and likelihood-ratio bounds of CauseSpecificFrailty and the nested frailty; python fits.py OUT cause|nested N"""
import sys,time,pickle,warnings,numpy as np
from surpyval.recurrent import *
from surpyval.recurrent.competing_risks import CauseSpecificFrailty
out,what,N=sys.argv[1],sys.argv[2],int(sys.argv[3]); r=np.random.default_rng(9300 if what=='cause' else 9400); R=[]
def cause(rep):
    n=int(r.integers(12,30)); th=[0,.3,1.,4.][rep%4]; x=[];i=[];c=[];e=[];Z=[];tl=[]
    late=rep%3
    for k in range(n):
        u=r.gamma(1/th,th) if th else 1.; z=r.normal(); s=0. if late==0 else float(r.uniform(0,20))*(late>0); end=s+r.uniform(20,80); ev=[]
        for q,(a,b,g) in {'a':(20,1.3,.4),'b':(30,.9,-.2)}.items():
            la=u*np.exp(g*z)*((end/a)**b-(s/a)**b); m=min(r.poisson(la),30)
            t=a*((s/a)**b+r.uniform(size=m)*((end/a)**b-(s/a)**b))**(1/b)
            if rep%5==4: t=np.clip(np.ceil(t),None,end)
            ev+=[(v,q) for v in t]
        ev.sort()
        for v,q in ev: x.append(v);i.append(k);c.append(0);e.append(q);Z.append([z]);tl.append(s)
        x.append(end);i.append(k);c.append(1);e.append(None);Z.append([z]);tl.append(s)
    kw=dict(x=x,i=i,c=c,e=e,baseline=[Duane,CrowAMSAA,CoxLewis,HPP][int(r.integers(4))])
    if rep%2: kw['Z']=np.array(Z)
    if late: kw['tl']=tl
    return lambda:CauseSpecificFrailty.fit(**kw)
def nested(rep):
    G=int(r.integers(4,9)); x=[];i=[];c=[];Z=[];tl=[];cl={};k=0; tc,ti=[(.3,.3),(0,.5),(.5,0),(1.5,1.)][rep%4]; late=rep%3; W={}
    win=rep%7==6
    for g in range(G):
        v=r.gamma(1/tc,tc) if tc else 1.
        for _ in range(int(r.integers(1,6))):
            u=v*(r.gamma(1/ti,ti) if ti else 1.); z=r.normal(); s=0. if (late==0 or win) else float(r.uniform(0,20)); end=s+r.uniform(20,80); a,b=12,1.2
            la=u*np.exp(.4*z)*((end/a)**b-(s/a)**b); m=min(r.poisson(la),40); t=np.sort(a*((s/a)**b+r.uniform(size=m)*((end/a)**b-(s/a)**b))**(1/b))
            if win: ga=end*.4,end*.6; t=t[(t<=ga[0])|(t>ga[1])]; W[k]=[(0.,ga[0]),(ga[1],end)]
            for q in t: x.append(q);i.append(k);c.append(0);Z.append([z]);tl.append(s)
            if not win: x.append(end);i.append(k);c.append(1);Z.append([z]);tl.append(s)
            cl[k]=g;k+=1
    d=[CrowAMSAA,Duane,CoxLewis,HPP][int(r.integers(4))]; kw=dict(x=x,i=i,c=c,cluster=cl,frailty='gamma',nested=True)
    if win: kw['windows']=W; return lambda:d.fit(**kw)
    if late: kw['tl']=tl
    if rep%2: return lambda:ProportionalIntensityNHPP.fit(Z=np.array(Z),baseline=d,**kw)
    return lambda:d.fit(**kw)
for rep in range(N):
    if rep not in (4,5,8,9,10,16,17,26,32,33,38,40): nested(rep); continue
    f={'cause':cause,'nested':nested}[what](rep); row=dict(rep=rep)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always'); t0=time.process_time()
        try:
            m=f(); row['fit']=(np.asarray(m._p() if hasattr(m,'_p') else m.params,float),float(m.neg_ll()),m.maximum,m.maximum_gap); row['tf']=time.process_time()-t0; row['b']={}
            t0=time.process_time()
            for name in list(m.param_names if hasattr(m,'param_names') else m.parameter_names):
                try: row['b'][name]=np.asarray(m.param_cb(name,method='lr'),float)
                except Exception as q: row['b'][name]=repr(q)[:200]
            row['tb']=time.process_time()-t0
        except Exception as q: row['fit']=repr(q)[:300]
    row['w']=[str(a.message)[:300] for a in w]; R.append(row); pickle.dump(R,open(out,'wb'))
    print(rep,row.get('tf'),row.get('tb'),str(row['fit'])[:90],[v for v in row.get('b',{}).values() if isinstance(v,str)][:1],flush=True)
