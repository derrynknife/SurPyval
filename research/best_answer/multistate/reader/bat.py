"""Small samples for every multi-state and competing-risks fitter of the branch: a line of JSON for each fit."""
import sys,json,warnings,signal,time
import numpy as np, surpyval as sp
np.seterr(all="ignore")
class Slow(Exception): pass
def al(*a): raise Slow()
signal.signal(signal.SIGALRM,al)
def flat(m):
    out=[]
    for a in ("params","betas"):
        v=getattr(m,a,None)
        if v is not None and not callable(v) and not isinstance(v,dict): out+=[float(u) for u in np.ravel(np.asarray(v,float))]
    if not out:
        for d in getattr(m,"models",{}).values(): out+=[float(u) for u in np.ravel(d.params)]
    return out
def rec(name,f,s,sh):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); signal.alarm(60); t=time.perf_counter()
        try:
            m=f(); t=time.perf_counter()-t; signal.alarm(60)
            o=dict(max=str(m.maximum),nll=float(m.neg_ll()),p=flat(m),gap=getattr(m,"maximum_gap",None))
            if hasattr(m,"maximum_exists"):
                try:
                    from surpyval.utils.maximum_check import existence
                    q=existence(m); o["ex"]=str(q.exists); o["why"]=q.why[:120]; o["th"]=q.theorem
                    if "--check" in sys.argv: k=m.maximum_check(); o["check"]=k.status; o["cth"]=k.theorem; o["by"]=k.by
                except Slow: o["check"]="slow"
                except Exception as e: o["ex"]="FAILS "+repr(e)[:150]
        except Slow: o=dict(max="SLOW")
        except Exception as e: t=time.perf_counter()-t; o=dict(max="RAISES "+type(e).__name__,msg=" ".join(str(e).split())[:200])
        signal.alarm(0)
    o.update(name=name,seed=s,shape=sh,t=round(t,4) if t<1e5 else None,warn=[" ".join(str(a.message).split())[:160] for a in w if issubclass(a.category,UserWarning)]); print(json.dumps(o),flush=True)
KIND=("ordinary","one age","few","late looks","touching","unknown","scale big","scale small")
def crisks(s):
    r=np.random.default_rng(11000+s); k=KIND[s%8]; n=int(r.integers(4,14)) if k!="ordinary" else int(r.integers(15,40)); K=int(r.integers(2,4))
    life=r.weibull(r.choice([.8,1.5,3.]),(n,K))*r.uniform(6,14,K); t=life.min(1); e=np.array(list("abc"),dtype=object)[life.argmin(1)]
    if k=="one age": lo=np.zeros(n); hi=np.full(n,5.); c=np.where(t<5,2,1); lo=np.where(c==1,5.,lo)
    else:
        w=r.integers(1,5,n).astype(float) if k!="touching" else np.full(n,3.); lo=np.floor(t/w)*w; hi=lo+w; c=np.full(n,2); 
        if k=="few": lo=r.integers(0,4,n).astype(float); hi=lo+r.integers(1,4,n)
        run=r.random(n)<.25; c[run]=1; hi=np.where(run,lo+1.,hi); lo=np.where(run,lo+1.,lo)
        kn=(r.random(n)<.25)&~run&(k!="late looks"); lo=np.where(kn,np.round(t,1)+.1,lo); hi=np.where(kn,lo,hi); c[kn]=0
    if k=="late looks": lo=lo+1; hi=hi+1
    u=(r.random(n)<.2)&(c==2)&(k=="unknown"); e[u]=None; e[c==1]=None
    f={"scale big":1e6,"scale small":1e-6}.get(k,1.); return k,r,np.c_[lo,hi]*f,e,c
def visits(s,K,back):
    r=np.random.default_rng(12000+s); k=("ordinary","equal","few","fast","slow","start late")[s%6]; m=int(r.integers(3,9)) if k=="few" else int(r.integers(10,40)); X=[];S=[];I=[]
    q=r.uniform(.05,.6,(K,K))*({"fast":8.,"slow":.1}.get(k,1.))
    for u in range(m):
        t=0. if k!="start late" else float(r.integers(0,4)); a=0 if r.random()<.7 else int(r.integers(0,K-1)); 
        for v in range(int(r.integers(2,6))):
            X.append(round(t,2));S.append(a);I.append(u); d=1. if k=="equal" else round(float(r.uniform(.3,2.)),2); end=t+d
            while True:
                to=[j for j in range(K) if j!=a and ((a,j) in back)]
                if not to: t=end; break
                R=np.array([q[a,j] for j in to]); w=r.exponential(1/R.sum())
                if t+w>end: t=end; break
                t+=w; a=int(r.choice(to,p=R/R.sum()))
    return k,r,np.array(X),np.array(S),np.array(I)
T={"two way":(2,[(0,1),(1,0)]),"illness":(3,[(0,1),(0,2),(1,2)]),"two ends":(3,[(0,1),(0,2)]),"one way":(2,[(0,1)]),"chain":(3,[(0,1),(1,2)]),"recovery":(3,[(0,1),(1,0),(0,2),(1,2)]),"circle":(3,[(0,1),(1,2),(2,0)])}
def main():
    what,lo,hi=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
    for s in range(lo,hi):
        if what=="cr":
            k,r,X,e,c=crisks(s); go=lambda q,f: rec(q,f,s,k)
            for q in ("Weibull","LogNormal","Exponential","Rayleigh","Normal","Gamma","LogLogistic"): go("PCR "+q,lambda:sp.ParametricCompetingRisks.fit(X,e,c=c,dist=getattr(sp,q)))
            L={v:getattr(sp,("Weibull","Exponential","LogNormal")[j]) for j,v in enumerate("abc") if v in set(e)}
            go("PCR mixed",lambda:sp.ParametricCompetingRisks.fit(X,e,c=c,dist=L))
            lo_=X[:,0]; tl=np.round(lo_*r.random(len(c))*.8,7); go("PCR Exponential late entry",lambda:sp.ParametricCompetingRisks.fit(X,e,c=c,dist=sp.Exponential,tl=tl)); go("PCR Weibull late entry",lambda:sp.ParametricCompetingRisks.fit(X,e,c=c,tl=tl))
            Z=r.integers(0,2,(len(c),1)).astype(float)
            for q in ("ExponentialPH","WeibullPH","LogNormalAFT"): go("PCRR "+q,lambda:sp.ParametricCompetingRisksRegression.fit(X,Z,e,c=c,model=getattr(sp,q)))
            st=np.full(len(c),"w",object); ee=np.where(c==1,None,e).astype(object)
            if k!="unknown":
                for q in ("Weibull","Exponential"):
                    for ck in ("forward","reset"): go(f"PMS {q} {ck}",lambda:sp.ParametricMultiState.fit(np.where(c==2,np.nan,X[:,0]),ee,st,xl=np.where(c==2,X[:,0],np.nan),xr=np.where(c==2,X[:,1],np.nan),dist=getattr(sp,q),clock=ck))
        if what=="panel":
            for nm,(K,tr) in T.items():
                k,r,x,st,i=visits(s,K,tr); go=lambda q,f: rec(q+" "+nm,f,s,k); Z=(i%2)[:,None].astype(float); kw=dict(i=i,transitions=tr)
                go("Panel",lambda:sp.PanelMultiState.fit(x,st,**kw)); go("PanelR",lambda:sp.PanelMultiStateRegression.fit(x,Z,st,**kw))
                if s%3==0: go("Panel pci",lambda:sp.PanelMultiState.fit(x,st,pci=[2.],**kw))
                if s%3==1 and nm in("illness","one way","chain"):
                    ob=np.where((st==K-1)&(np.r_[False,i[1:]==i[:-1]])&(np.r_[-1,st[:-1]]!=K-1),"exact","panel"); go("Panel exact",lambda:sp.PanelMultiState.fit(x,st,obstype=ob,**kw))
                if s%3==2 and nm in("illness","chain","two way"): go("Panel wrong",lambda:sp.PanelMultiState.fit(x,st,misclassification=[(0,1),(1,0)] if nm!="two way" else [(0,1)],**kw))
        if what=="ppanel":
            for nm,(K,tr) in T.items():
                k,r,x,st,i=visits(s,K,tr); go=lambda q,f: rec(q+" "+nm,f,s,k); Z=(i%2)[:,None].astype(float); kw=dict(i=i,transitions=tr)
                for q in ("Exponential","Weibull"):
                    for ck in ("forward","reset"):
                        if ck=="reset" and nm in("two way","recovery","circle"): continue
                        go(f"PP {q} {ck}",lambda:sp.ParametricPanelMultiState.fit(x,st,dist=getattr(sp,q),clock=ck,**kw))
                if nm in("one way","two ends"): go("PPR ExponentialPH",lambda:sp.ParametricPanelMultiStateRegression.fit(x,Z,st,model=sp.ExponentialPH,**kw)); go("PPR WeibullPH",lambda:sp.ParametricPanelMultiStateRegression.fit(x,Z,st,model=sp.WeibullPH,**kw))
if __name__=="__main__": main()
