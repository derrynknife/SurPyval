import sys,warnings,time;import numpy as np,mpmath as mp
from collections import Counter
from scipy.optimize import minimize
from surpyval.recurrent import LittlewoodVerrall
from surpyval.recurrent.software.littlewood_verrall import _Gaps
from surpyval.recurrent.software._gap_cover import prove_gaps,no_best_gaps
from surpyval.utils.no_maximum import NoFiniteMaximumError
mp.mp.dps=40
def prof(U,t,s,g):
    U=np.atleast_2d(U);p0,p1=np.exp(U[:,:1]),np.exp(U[:,1:2]);psi=p0*(1-g)+p1*g;n=t.size
    T=np.r_[t,s]
    with np.errstate(all="ignore"):
        S=np.sum(np.log1p(T/psi),1); return n*np.log(n/S)-n-np.sum(np.log(psi[:,:-1]+t),1)
def lim(U,t,s,g):
    U=np.atleast_2d(U);m=np.exp(U[:,:1])*(1-g)+np.exp(U[:,1:2])*g;n=t.size;T=np.r_[t,s]
    with np.errstate(all="ignore"):
        k=np.sum(T/m,1)/n; return -n*np.log(k)-np.sum(np.log(m[:,:-1]),1)-n
def mpll(p,t,s,g):
    a,p0,p1=[mp.mpf(float(v)) for v in p];v=mp.mpf(0)
    for ti,gi in zip(t,g): 
        q=p0*(1-mp.mpf(gi))+p1*mp.mpf(gi);v+=mp.log(a)-a*mp.log1p(mp.mpf(ti)/q)-mp.log(q+mp.mpf(ti))
    return v-a*mp.log1p(mp.mpf(s)/p1)
def best(f,t,s,g,A):
    G=np.array(np.meshgrid(A,A,indexing="ij"));v=f(G.reshape(2,-1).T,t,s,g).reshape(A.size,A.size);v[~np.isfinite(v)]=-np.inf
    w=np.pad(v,1,constant_values=-np.inf);pk=np.ones(v.shape,bool)
    for i in(-1,0,1):
        for j in(-1,0,1): pk&=v>=w[1+i:w.shape[0]-1+i,1+j:w.shape[1]-1+j]
    out=[]
    ix=np.argwhere(pk);ix=ix[np.argsort(-v[tuple(ix.T)])][:4]
    for i,j in ix:
        h=A[1]-A[0];x=np.array([A[i],A[j]])
        r=minimize(lambda u:-f(u,t,s,g)[0] if np.isfinite(f(u,t,s,g)[0]) else 1e300,x,method="Nelder-Mead",options=dict(xatol=1e-9,fatol=1e-12,maxiter=600,initial_simplex=[x,x+[h,0],x+[0,h]]))
        out.append((-r.fun,r.x))
    return sorted(out,key=lambda z:-z[0])
def make(r):
    n=int(r.choice([5,6,8,15,40]));sc=r.choice(["pareto","exp","shrink","wild","equal","huge","ties"])
    if sc=="pareto": t=r.pareto(r.choice([.5,1,3]),n)+1e-3
    elif sc=="exp": t=r.exponential(np.linspace(1,r.choice([.05,1,20]),n))
    elif sc=="shrink": t=r.exponential(1.0,n)*(1.001-np.arange(n)/n)**r.choice([1,2,4])
    elif sc=="wild": t=10.0**r.uniform(-6,6,n)
    elif sc=="equal": t=1+10.0**-r.uniform(1,10)*r.random(n)
    elif sc=="huge": t=10.0**r.choice([-9,9])*r.pareto(1.5,n)+1e-12
    else: t=np.round(r.pareto(1.,n)*3)+1
    s=0. if r.random()<.5 else float(r.exponential(t[-1])*r.choice([.01,1,10]))
    return sc,t,s,int(r.integers(1,3))
if __name__=="__main__":
    r=np.random.default_rng(int(sys.argv[1]));C=Counter();tm=[]
    for k in range(int(sys.argv[2])):
        sc,t,s,pw=make(r);D=_Gaps(t,s,pw);n=t.size;idx=np.arange(1.,n+2)**pw;g=(idx-1)/(idx[-1]-1)
        c=np.log(t.mean()); 
        A=c+np.linspace(-34,14,96);B=best(prof,t,s,g,A);Lm=best(lim,t,s,g,c+np.linspace(-34,14,96))[0][0]
        end=-np.inf
        if s==0:
            z=np.linspace(-22,16,400);zz=np.linspace(-45,16,2400);q=lambda a:np.nan_to_num(prof(np.c_[np.atleast_1d(a),np.full(np.size(a),c-600)],t,s,g),nan=-np.inf)
            ev=q(c+zz);j=np.argsort(-ev)[:1][0];from scipy.optimize import minimize_scalar as ms
            end=max(ev[j],-ms(lambda a:-q(a)[0],bounds=(c+zz[max(j-1,0)],c+zz[min(j+1,2399)]),method="bounded",options=dict(xatol=1e-11)).fun)
        top=B[0][0];warn=0;t0=time.time();msg=""
        try:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always");m=LittlewoodVerrall.fit(np.r_[t,s] if s else t,c=[0]*n+[1] if s else None,gaps=True,psi={1:"linear",2:"quadratic"}[pw]);warn=len(w)
            tag=m.maximum
        except NoFiniteMaximumError as e: tag="alpha" if "alpha has no" in str(e) else "psi";msg="proven" if "more than at any" in str(e) or tag=="psi" else "after search"
        except Exception as e: tag=type(e).__name__;C[tag]+=1;print(tag,sc,n,str(e)[:90]);continue
        tm.append(time.time()-t0);C[sc,tag]+=1
        if tag in("alpha","psi"):
            if top>max(Lm,end)+1e-7: print("REFUSED",tag,msg,sys.argv[1],k,sc,n,"best above limits by",top-max(Lm,end),B[0][1]-c,"limits",Lm,end,list(t) if n<9 else "",s,pw)
            continue
        p=np.exp(m._u);v=mpll(p,t,s,g)
        if tag=="verified":
            if top-float(v)>m.maximum_gap+1e-9*(1+abs(top)/100): print("FALSE-VERIFIED",sys.argv[1],k,sc,n,top-float(v),m.maximum_gap,p)
            if max(Lm,end)>float(v): print("VERIFIED<LIMIT",k,sc,max(Lm,end)-float(v))
        else: print("NP",tag,warn,sys.argv[1],k,sc,n,"short",top-float(v),"over limits",float(v)-Lm,float(v)-end,"no_best",no_best_gaps(D))
        # moved off / lower peaks
        for i,d in enumerate((1e-5,1e-3,.1,1.)):
            for u in ([B[0][1]] + [b[1] for b in B[1:] if b[0]<top-1e-5]):
                th=r.uniform(0,2*np.pi);e=np.array([np.cos(th),np.sin(th)]);lo,hi=0,12.
                for _ in range(40):
                    md=(lo+hi)/2
                    if top-prof(u+md*e,t,s,g)[0]>d: hi=md
                    else: lo=md
                x=u+hi*e;pp=np.exp(x);psi=pp[0]*(1-g)+pp[1]*g;a=n/np.sum(np.log1p(np.r_[t,s]/psi))
                if r.random()<.3: a*=1+np.sqrt(2*d/n)
                true=top-float(mpll((a,*pp),t,s,g));o=prove_gaps(D,(a,*pp));C["moved"]+=1
                if o[0] is not None and o[0]<true-1e-9*(1+abs(top)/100): print("MOVED-PROVEN",k,sc,d,true,o[0])
                if o[1] is not None and mpll(o[1],t,s,g)<=mpll((a,*pp),t,s,g): print("BETTER-WORSE",k,sc,d)
    print({str(k):v for k,v in C.items()},"mean s",np.mean(tm),"max",max(tm))
