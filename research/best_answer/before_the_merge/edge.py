"""Data at the edges of their kinds, for: does a fit move to a runaway one? KIND from the environment"""
import os,numpy as np,surpyval as sp
W=os.environ['KIND']
def growth():
    import surpyval.recurrent as R
    P=[R.CrowAMSAA,R.Duane,R.CoxLewis,R.GoelOkumoto,R.MusaOkumoto,R.YamadaDelayedS,R.RayleighDefects,R.InflectionS]
    for s in range(1,99999):
        rng=np.random.default_rng([51,s]); di=P[int(rng.integers(8))]; T=100.; n=int(rng.choice([1,2,3,5,10])); k=['all at the end','last tenth','first tenth','ties at two times','one early rest at end','first counts only','last counts only','middle counts only','two systems one empty','systems of two lengths','change at a tie','change last','LV falling','LV rising','LV one long','early at 0+'][int(rng.integers(16))]
        c=lambda x:np.r_[np.zeros(len(x),int),1]; f=None
        if k=='all at the end': x=np.full(n,T); e=T
        elif k=='last tenth': x=np.sort(rng.uniform(90,100,n)); e=T
        elif k=='first tenth': x=np.sort(rng.uniform(.01,10,n)); e=T
        elif k=='early at 0+': x=np.sort(10.**rng.uniform(-9,-1,n)); e=T
        elif k=='ties at two times': x=np.sort(rng.choice(rng.uniform(1,99,2),n)); e=T
        elif k=='one early rest at end': x=np.r_[rng.uniform(1,50),np.full(n,T)]; e=T
        elif 'counts only' in k:
            g=np.linspace(0,T,6); v=np.zeros(5,int); j={'f':[0],'l':[4],'m':[2]}[k[0]]; v[j]=n
            if rng.random()<.5: v[int(rng.integers(5))]+=1
            f=lambda di=di,g=g,v=v:di.fit(np.column_stack([g[:-1],g[1:]]),i=np.ones(5),c=np.full(5,2),n=v)
        elif k=='two systems one empty':
            x=np.sort(rng.uniform(1,99,n)); f=lambda di=di,x=x,e=rng.choice([50.,100,500]):di.fit(np.r_[x,T,e],i=[1]*(len(x)+1)+[2],c=[0]*len(x)+[1,1])
        elif k=='systems of two lengths':
            a,b=np.sort(rng.uniform(.1,10,n)),np.sort(rng.uniform(80,1000,max(n//2,1))); f=lambda di=di,a=a,b=b:di.fit(np.r_[a,10,b,1000],i=[1]*(len(a)+1)+[2]*(len(b)+1),c=[0]*len(a)+[1]+[0]*len(b)+[1])
        elif k=='change at a tie': x=np.sort(np.r_[np.full(n,40.),rng.uniform(40,99,n),rng.uniform(1,40,int(rng.integers(0,3)))]); f=lambda di=di,x=x:R.ChangePoint(di,tau=40.).fit(np.r_[x,T],c=c(x))
        elif k=='change last': x=np.sort(np.r_[rng.uniform(1,60,n),np.full(int(rng.integers(1,4)),T)]); f=lambda di=di,x=x,t=float(rng.uniform(60,99.9)):R.ChangePoint(di,tau=t).fit(np.r_[x,T],c=c(x))
        else:
            m=max(n,2)+2; g={'LV falling':10.*.5**np.arange(m),'LV rising':.1*2.**np.arange(m),'LV one long':np.r_[np.ones(m-1),500.]}[k]*np.exp(rng.normal(0,.3,m)); e_=rng.choice([0,1.,100.]); f=lambda g=g,e_=e_,q=str(rng.choice(['linear','quadratic'])):R.LittlewoodVerrall.fit(np.r_[g,e_] if e_ else g,c=np.r_[np.zeros(len(g),int),1] if e_ else None,gaps=True,psi=q)
        if f is None: f=lambda di=di,x=x,e=e:di.fit(np.r_[x,e],c=c(x))
        yield '%d %s %s n=%d'%(s,k,getattr(di,'name',di),n),f
def cop():
    import surpyval.multivariate as mv
    F=dict(Clayton=mv.Clayton,Frank=mv.Frank,Gumbel=mv.Gumbel,Joe=mv.Joe,AMH=mv.AMH,Gaussian=mv.Gaussian)
    for s in range(1,99999):
        rng=np.random.default_rng([52,s]); fam=list(F)[s%6]; D=int(rng.choice([2,2,3])) if fam!='AMH' else 2; N=int(rng.choice([4,6,12,30])); x=np.exp(rng.normal(0,.5,(N,D))); c=np.zeros((N,D),int); k=['nearly all censored','one series censored','same order but one','two distinct values','opposite but one','censored at the same age','no row seen in both','one row far'][int(rng.integers(8))]
        if k=='nearly all censored': c[:]=1; c[0]=0; c[1,0]=0; c[2,1:]=0
        if k=='one series censored': c[:,0]=1; c[0,0]=0; c[1,0]=0
        if k=='same order but one': x=np.sort(x,0); x[[0,-1],1]=x[[-1,0],1]
        if k=='two distinct values': x=rng.choice([1.,3.],(N,D)); x[0]=1; x[1]=3
        if k=='opposite but one': x=np.sort(x,0); x[:,1]=x[::-1,1]; x[0,1]=x[-1,1]*.99
        if k=='censored at the same age': u=np.quantile(x,.3); c=(x>u).astype(int); x=np.minimum(x,u); c[0]=0
        if k=='no row seen in both': c=np.zeros((N,D),int); c[np.arange(N),np.arange(N)%D]=1
        if k=='one row far': x=np.sort(x,0); x[-1]*=100
        mk=[sp.Weibull,sp.LogNormal,sp.Exponential][int(rng.integers(3))]; km=rng.random()<.25
        yield '%d %s %s D=%d N=%d %s'%(s,k,fam,D,N,mk.name),(lambda fam=fam,x=x,c=c,mk=mk,D=D:F[fam].fit(x,c=c,margins=[mk]*D))
def deg():
    import surpyval.degradation as G
    for s in range(1,99999):
        rng=np.random.default_rng([53,s]); U=int(rng.choice([2,3,6])); kk=int(rng.choice([1,2,4])); p=int(rng.choice([0,1,1,2])); t=np.tile(np.arange(1,kk+1.),U)*rng.choice([1.,10.]); i=np.repeat(np.arange(U),kk); k=['two units','one stress nearly still','outlier','one step long','levels close','noise tiny at one stress','stresses confounded','few moves'][int(rng.integers(8))]
        z=rng.choice([0.,1.,2.],(U,max(p,1))); z[0]=0; z[1]=1
        dy=rng.gamma(2.,.5,(U,kk)); 
        if k=='one stress nearly still': dy[z[:,0]==0]*=1e-6
        if k=='outlier': dy[0,0]*=1e4
        if k=='levels close': z=1+1e-3*z
        if k=='noise tiny at one stress': dy[z[:,0]==1]=1+1e-6*rng.normal(size=dy[z[:,0]==1].shape)
        if k=='stresses confounded' and p==2: z[:,1]=z[:,0]*2+1e-3*rng.normal(size=U)
        if k=='few moves': dy=np.where(rng.random(dy.shape)<.6,0,dy); dy[1,0]=1.
        y=np.cumsum(dy,1).ravel(); Z=np.repeat(z,kk,0) if p else None; w=['GammaProcess','WienerProcess'][s%2]; kw={} if Z is None else dict(Z=Z)
        yield '%d %s %s U=%d k=%d p=%d'%(s,k,w,U,kk,p),(lambda w=w,t=t,y=y,i=i,kw=kw:getattr(G,w).fit(t,y,i,threshold=50.,**kw))
def semi():
    for s in range(1,99999):
        rng=np.random.default_rng([54,s]); N=int(rng.choice([5,8,14])); p=int(rng.choice([1,1,2])); Z=rng.normal(size=(N,p)) if rng.random()<.5 else rng.integers(0,2,(N,p)).astype(float); x=np.sort(np.ceil(rng.exponential(8,N))); k=['all fail at the last','late one at a time','intervals touching','intervals late','order by Z but one','one failure','PO late','left and right only'][int(rng.integers(8))]; c=(rng.random(N)<.3).astype(int); kw={}
        if k=='all fail at the last': c[:]=1; x[-3:]=x[-1]; c[-3:]=0
        if k=='late one at a time': kw['tl']=np.r_[0,np.minimum(x[:-1],x[1:]-1)]; 
        if k=='one failure': c[:]=1; c[int(rng.integers(N))]=0
        if k=='order by Z but one': c[:]=0; Z=np.sort(Z,0); Z[[0,-1]]=Z[[-1,0]]
        xx=x
        if k.startswith('interval') or k=='left and right only':
            w=rng.choice([2.,5.]); lo=np.floor(x/w)*w; hi=lo+w; c=np.where(rng.random(N)<.7,2,1); 
            if k=='left and right only': c=rng.choice([-1,1],N); c[:2]=[1,-1]
            xx=np.column_stack([np.where(c==2,lo,x),np.where(c==2,hi,x)])
            if k=='intervals late': kw['tl']=np.where(rng.random(N)<.7,np.maximum(np.where(c==2,lo,x)-1,0),0.)
        q=sp.ProportionalOdds if k=='PO late' else sp.CoxPH
        if k=='PO late': kw['tl']=np.floor(x*rng.uniform(0,.9,N))
        yield '%d %s N=%d p=%d'%(s,k,N,p),(lambda q=q,xx=xx,c=c,Z=Z,kw=kw:q.fit(xx,Z=Z,c=c,**kw))
cases=dict(growth=growth,cop=cop,deg=deg,semi=semi)[W]
