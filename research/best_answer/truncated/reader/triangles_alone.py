# Theorem 17 by itself: ceilings of triangles (Gamma, Beta, InverseGaussian, BirnbaumSaunders) against members in them, likelihood by the package. seed 17
import time,warnings,collections,numpy as np,surpyval as sp;warnings.simplefilter('ignore');np.seterr(all='ignore')
from surpyval.univariate.parametric.fitters import windowed_natural as W, windowed_birnbaum_saunders as B
from surpyval.univariate.parametric.fitters._truncated_maximum import truncated_rows
rng=np.random.default_rng(17);C=collections.Counter();t0=time.time();i=0;worst=np.inf
while time.time()-t0<40:
    i+=1;name=['Gamma','Beta','InverseGaussian','BirnbaumSaunders'][i%4];D=getattr(sp,name);top=1. if name=='Beta' else 10.
    x=[];c=[];tl=[];tr=[];n=[]
    for _ in range(rng.integers(2,7)):
        p=np.sort(rng.uniform(.02,.98,4))*top;k=rng.integers(0,4)
        x.append([[p[1],p[1]],[p[1],p[1]],[p[2],p[2]],[p[1],p[2]]][k]);c.append([0,1,-1,2][k]);n.append(int(rng.integers(1,30)))
        tl.append(p[0] if rng.random()<.6 else 0.);tr.append(p[3] if rng.random()<.5 else (1. if name=='Beta' else np.inf))
    data=sp.SurpyvalData(np.array(x),c=c,n=n,tl=tl,tr=tr);rows=truncated_rows(D,data)
    if rows is None or not len(rows.n):continue
    if name=='BirnbaumSaunders':u,unit=B._units(rows);look=B._Look(u)
    else:f=W.FAMILIES[name+'_'];u,unit=W._units(f,rows);look=W._Look(f,u)
    c0=np.exp(rng.normal(.5,1.2,(12,1,2)));T=np.maximum(c0+np.exp(rng.uniform(-5,0,(12,1,1)))*c0*rng.normal(0,1,(12,3,2)),0.)
    if rng.random()<.3:T[:,0,rng.integers(0,2)]=0
    t,_=look.ceilings(T)
    for _ in range(4):
        w=rng.dirichlet([.5]*3,12);q=np.einsum('ki,kij->kj',w,T)
        for k in range(12):
            if min(q[k])<=1e-6 or not np.isfinite(t[k]):continue
            uu,vv=q[k]
            if name=='BirnbaumSaunders':par=(1/np.sqrt(uu*vv),vv/uu*unit)
            else:par=W._back(name+'_',uu,vv,unit)
            v=-float(D._neg_ll_func(data,*par,0.,0.,1.));e=data.x_o
            J=np.sum(data.n_o*(np.log(e) if name in('Gamma','InverseGaussian') else np.log(e)+np.log1p(-e) if name=='Beta' else np.log(unit)))
            if not np.isfinite(v):continue
            v+=J;C[name]+=1;g=t[k]-v
            if g<-1e-7*max(1,abs(v)):C[name+' ABOVE']+=1;print(name,uu,vv,t[k],v) if C[name+' ABOVE']<4 else 0
            worst=min(worst,g)
print(dict(C),worst)
