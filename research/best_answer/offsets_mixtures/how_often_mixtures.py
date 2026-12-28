import surpyval as s,numpy as np,time,sys
from collections import Counter
from surpyval.univariate.parametric import _mixture_proof as M
rng=np.random.default_rng(int(sys.argv[1])); st=Counter(); t0=time.time(); T=0;K=0
while time.time()-t0<20:
    name=str(rng.choice(['Exponential','Rayleigh','Geometric','Poisson'])); d=getattr(s,name)
    n=int(rng.integers(10,80)); ra=rng.choice([5,20]); z=rng.random(n)<rng.uniform(.2,.8)
    p1,p2=(1.,ra) if name!='Geometric' else (.5,.5/ra)
    f=lambda p:{'Exponential':lambda:rng.exponential(p,n),'Rayleigh':lambda:rng.rayleigh(p,n),'Geometric':lambda:rng.geometric(p,n),'Poisson':lambda:rng.poisson(p,n)}[name]()
    x=np.where(z,f(p1),f(p2)).astype(float); c=np.zeros(n,int)
    if name!='Poisson' and rng.random()<.5:
        u=rng.random(n); c=np.where(u<.2,1,np.where(u<.3,-1,0))
    D=s.SurpyvalData(x,c=c); q=(1/p1,1/p2) if name=='Exponential' else (p1,p2)
    t=time.time(); r=M.prove_mixture(d,D,[.5,.5],q); T+=time.time()-t; K+=1
    why='ok'
    if r is None:
        rows=M._rows_of(d,D); 
        with np.errstate(all='ignore'):
            pol=M._polished(rows,np.array([.5,.5]),rows.back(np.array(q)))
            if pol is None: why='no peak found'
            else:
                w,u=pol; tt=M._terms_of(rows,np.log(w),u); g=np.linspace(u.min()-15,u.max()+15,4001); v=tt.at(g)[0]; i=v.argmax(); why='D>0' if v[i]>1e-6 else 'missed %g'%v[i]
                if why!='D>0': print(name,w,u,v[i],g[i],n)
                elif v[0]>1e-6: why='D>0 at rate 0'
    st[name,bool((c!=0).any()),why]+=1
for a in sorted(st,key=str): print(a,st[a])
print(K,T/K)
