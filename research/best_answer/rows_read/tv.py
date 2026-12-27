import warnings; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp
inf=np.inf; print(sp.__file__)
def tb(x,c,n,e="Kaplan-Meier",**k): return sp.Turnbull.fit(x=x,c=c,n=n,turnbull_estimator=e,**k)
base=[[3.,3],[5,5],[8,8],[9,9]]
print("Default estimator, 4 exact + one in (4,7], plus k units running at age a: cb at 5.5")
for a in(0.,1.,2.9):
    for k in(0,10,300): m=tb(base+[[4,7]]+([[a,a]] if k else []),[0,0,0,0,2]+([1] if k else []),[1]*5+([k] if k else []),"Fleming-Harrington"); print("  a",a,"k",k,"sf",m.sf([5.5]).round(3),m.cb([5.5]).round(3).tolist(),"| the same with 5.5 known instead (Kaplan-Meier):",sp.KaplanMeier.fit(np.r_[3.,5,8,9,5.4,[a]*(k>0)],c=[0]*5+[1]*(k>0),n=[1]*5+[k]*(k>0)).cb([5.5]).round(3).tolist())
print("An ordinary sample: 60 units, half withdrawn early; ONE failure given as a narrow interval")
g=np.random.default_rng(0); life=np.round(10*g.weibull(2.,60)+.5,2); w=np.round(g.uniform(0,6,60),2); c=np.where(life>w+4,1,0); x=np.where(c==1,w+1e-2,life)
i=int(np.flatnonzero(c==0)[0]); print("   censored",c.sum())
A=sp.KaplanMeier.fit(x,c=c); X=np.column_stack([x,x]); X[i]=[x[i]-.02,x[i]+.02]; c2=c.copy(); c2[i]=2
for t in(5.,8.,11.):
    r=[A.cb([t]).round(3).tolist(),tb(X,c2,np.ones(60,int)).cb([t]).round(3).tolist(),tb(X,c2,np.ones(60,int),"Fleming-Harrington").cb([t]).round(3).tolist()]; print("   age",t,"sf",A.sf([t]).round(3),"KM",r[0],"Turnbull, one narrow interval",r[1],"default",r[2])
print("Coverage at 95% of cb(8) of S(8), 60 units, 60% withdrawn before 4, inspected every 1:")
hit=[0,0,0]; N=400; S8=np.exp(-(8/10)**2.)
for s in range(N):
    g=np.random.default_rng(5000+s); life=10*g.weibull(2.,60); w=np.where(g.random(60)<.6,g.uniform(0,4,60),20.); c=(life>w).astype(int); lo=np.floor(life); X=np.where(c[:,None]==1,np.column_stack([w,w]),np.column_stack([lo,lo+1]))
    for j,m in enumerate((tb(X,np.where(c==1,1,2),np.ones(60,int)),tb(X,np.where(c==1,1,2),np.ones(60,int),"Fleming-Harrington"),sp.KaplanMeier.fit(np.where(c==1,w,life),c=c))):
        b=np.ravel(m.cb([8.])); hit[j]+=b.min()<=S8<=b.max()
print("   Turnbull (Kaplan-Meier)",hit[0]/N,"default",hit[1]/N,"| exact lives, KaplanMeier",hit[2]/N,"of",N)
