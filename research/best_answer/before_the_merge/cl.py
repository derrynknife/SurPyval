import numpy as np,surpyval as sp,surpyval.degradation as D,surpyval.univariate.joint as J,warnings
def say(t,f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try: m=f(); print(t,'->',getattr(m,'maximum',None),getattr(m,'maximum_exists','-'),np.round(np.ravel(getattr(m,'params',[np.nan])),3)[:4],[str(q.message)[:110] for q in w][:2])
        except Exception as e: print(t,'->',type(e).__name__,str(e)[:330])
rng=np.random.default_rng(3); t=np.tile([1.,2,3,4],5); i=np.repeat(np.arange(5),4); noise=np.cumsum(rng.gamma(4,.25,(5,4)),1).ravel()
say('gamma exact path',lambda:D.GammaProcess.fit(t,2*t,i,threshold=20))
z=np.repeat([0.,1,1,2,2],4); y0=noise.copy(); y0[:4]=0
say('gamma, nothing moved at a stress',lambda:D.GammaProcess.fit(t,y0,i,threshold=20,Z=z)); say('wiener, same',lambda:D.WienerProcess.fit(t,y0,i,threshold=20,Z=z))
xx=np.repeat([1.,5,10],4); say('destructive exact',lambda:D.DestructiveDegradation.fit(xx,100-3*xx,threshold=50,distribution=sp.Normal)); say('destructive best, on sqrt path',lambda:D.DestructiveDegradation.fit(xx,100-9*np.sqrt(xx),threshold=50,distribution=sp.Normal,transform='best'))
say('destructive one time',lambda:D.DestructiveDegradation.fit(np.full(6,5.),[80,82,79,85,81,80.5],threshold=50,distribution=sp.Normal)); say('destructive censored run off',lambda:D.DestructiveDegradation.fit([1,1,5,5],[90,88,60,61],threshold=50,c=[0,0,-1,-1],distribution=sp.Normal))
N=12; life=5+10*rng.random(N); ml=[{float(a):1+.2*k_*a+.1*k_ for a in np.arange(0,life[k_],1.5)} for k_ in range(N)]
for how in('MLE','two-stage'): say('joint, readings on their paths, '+how,lambda:J.WeibullJointPH.fit(life,c=[0]*8+[1]*4,markers=ml,how=how))
y=np.cumsum(rng.gamma(1e7*1.,1e-7,(5,4)),1).ravel(); say('gamma very precise',lambda:D.GammaProcess.fit(t,y,i,threshold=20)); 
x=np.array([3,5,8,9,12,14,15,20.]); Z=np.column_stack([rng.normal(size=8),np.r_[np.zeros(7),1]]); say('cox interval, column that drops out',lambda:sp.CoxPH.fit(np.column_stack([np.where(np.arange(8)<4,x-2,x),x]),Z=Z,c=np.where(np.arange(8)<4,2,np.where(np.arange(8)==7,1,0))))
