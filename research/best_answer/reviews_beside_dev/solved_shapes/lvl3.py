import sys,warnings,numpy as np,surpyval as sp,pickle; warnings.simplefilter("ignore"); from surpyval.univariate.parametric.fitters import _solved_shapes as Z; from surpyval import SurpyvalData; o=[]
for nm,lim in(("ExpoWeibull",(-6,12)),):
    D=getattr(sp,nm); kind=Z._family(D); c=0
    for j in range(700):
        q=np.random.default_rng([281228,75,j]); m=int(q.integers(5,14)); y=np.exp(q.normal(0,1,m)); h=np.exp(np.abs(q.normal(0,q.choice([.1,1.]),m))); k=q.choice(3,m,p=[.4,.3,.3]); lo=np.where(k==0,y,np.where(k==1,y/h,np.where(q.uniform(size=m)<.5,0,y))); hi=np.where(k==0,y,np.where(k==1,y*h,np.where(lo==0,y,np.inf))); n=q.integers(1,40,m)
        try: sc=Z.rows_of(D,SurpyvalData(xl=lo,xr=hi,n=n))
        except Exception: continue
        if sc is None: continue
        with np.errstate(all="ignore"):
            t=[u for u in Z._humps(kind,sc) if u[2]>0 and lim[0]<u[1][0]<lim[1]]
            if len(t)<2 or abs(t[0][1][0]-t[1][1][0])<.3 or not all(Z._shown(kind,sc.rows,*u) for u in t[:2]): continue
        c+=1; o.append((nm,lo,hi,n,t[0][0]-t[1][0],t[0][1],t[1][1]))
    print(nm,"sets with two real peaks",c,flush=True)
o.sort(key=lambda u:u[4]); pickle.dump(o,open("mp/lvl3.pkl","wb")); [print(u[0],len(u[1]),u[4],u[5],u[6]) for u in o[:8]]
