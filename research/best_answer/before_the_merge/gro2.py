import numpy as np,surpyval.recurrent as R
B=[lambda m:m.cif([5.,20.,60.]),lambda m:m.cif_cb([10.,30.]) if hasattr(m,'cif_cb') else m.cb([10.,30.]),lambda m:m.standard_errors() if not isinstance(m.standard_errors(),dict) else list(m.standard_errors().values())]
P=dict(HPP=R.HPP,CrowAMSAA=R.CrowAMSAA,Duane=R.Duane,CoxLewis=R.CoxLewis,GoelOkumoto=R.GoelOkumoto,MusaOkumoto=R.MusaOkumoto,YamadaDelayedS=R.YamadaDelayedS,RayleighDefects=R.RayleighDefects,InflectionS=R.InflectionS)
def cases():
    for s in range(20001,29000):
        rng=np.random.default_rng([3131,s]); k=['one','one','many','counts','many counts','late','window','change','change given','change','change given','effort','change','late'][int(rng.integers(14))]; dn=list(P)[int(rng.integers(len(P)))]; di=P[dn]; T=float(rng.choice([20,50,100])); n=int(rng.choice([2,4,8,20,60])); sh=rng.choice([.4,.7,1,1.6,3]); ev=lambda n:np.sort(T*rng.random(n)**(1/sh)).round(int(rng.choice([1,2,6])))+.1
        if k in('one','window','change','change given','LSQ','late'):
            x=ev(max(n,8) if 'change' in k else n); kw=dict(x=np.r_[x,T+1],c=np.r_[np.zeros(len(x),int),1])
            if k=='late': st=float(x[0]*rng.random()); kw['tl']=st
            if k=='window': kw=dict(x=x)
            if k=='LSQ': kw['how']='MSE'
            if k=='change': f=lambda kw=kw,di=di:R.ChangePoint(di).fit(**kw)
            elif k=='change given': f=lambda kw=kw,di=di,t=float(np.median(x)):R.ChangePoint(di,tau=t).fit(**kw)
            else: f=lambda kw=kw,di=di:di.fit(**kw)
        elif k=='effort':
            x=ev(max(n,8)); f=lambda di=di,x=x,T=T:R.EffortClock(di,R.EffortTable([0,T/3,T+2],[0,T/6,T*1.2])).fit(np.r_[x,T+1],c=np.r_[np.zeros(len(x),int),1])
        elif k=='many':
            x,i,c=[],[],[]
            for u in range(int(rng.choice([2,3,6]))):
                e=ev(int(rng.integers(0,8))); x+=list(e)+[T*rng.uniform(1.01,1.5)]; i+=[u]*(len(e)+1); c+=[0]*len(e)+[1]
            f=lambda di=di,x=x,i=i,c=c:di.fit(x,i=i,c=c)
        elif k in('counts','many counts'):
            xl,n_,i=[],[],[]
            for u in range(1 if k=='counts' else 3):
                g=np.linspace(0,T,int(rng.choice([4,7,13]))); lam=30*np.diff((g/T)**sh); v=rng.poisson(lam); xl+=[list(p) for p in zip(g[:-1],g[1:])]; n_+=list(v); i+=[u]*len(v)
            f=lambda di=di,xl=xl,n_=n_,i=i:di.fit(np.array(xl),i=i,c=np.full(len(i),2),n=n_)
        elif k in('JM','LV'):
            g=rng.exponential(1+np.arange(n)*rng.choice([0,.2,1.])).round(3)+.001; dn=k; cc=np.r_[np.zeros(n-1,int),1] if rng.random()<.5 else None
            f=lambda g=g,cc=cc,q=(R.JelinskiMoranda if k=='JM' else R.LittlewoodVerrall),kk=({} if k=='JM' else dict(psi=str(rng.choice(['linear','quadratic'])))):q.fit(g,c=cc,gaps=True,**kk)
        else:
            m=int(rng.choice([3,4,6,12])); tr=rng.integers(1,12,m); pr=np.clip(.6*np.arange(1,m+1.)**-rng.choice([0,.5,1.]),0,1); fa=rng.binomial(tr,pr); dn=['CrowAMSAADiscrete','LloydLipow','GompertzGrowth','ModifiedGompertzGrowth'][int(rng.integers(4))]
            if k=='conf' and rng.random()<.5: fa[0]=tr[0]
            f=lambda q=getattr(R,dn),fa=fa,tr=tr:q.fit(fa,tr)
        yield '%d %s %s n=%d T=%g'%(s,k,dn,n,T),f,B
