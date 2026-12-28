"""A Weibull (and by the log ages a Gumbel) with two peaks a little apart in height, a log-likelihood of a million, the larger shape the lower one: what does solve=True say?"""
import sys,warnings,collections as C,numpy as np,surpyval as sp; warnings.simplefilter("ignore"); sys.path[:0]=["mp","/home/user/wt-s3/research/best_answer/solved_many_peaks"]; from samples import scales; from ref import Curve,exact,level; print(sp.__file__[:22]); INF=np.inf; cnt=C.Counter()
R=scales(2,40,1000); base=np.array([q[4] for q in R]); 
def tops(n):
    T=sorted(Curve("Weibull",[(*q[:4],float(v)) for q,v in zip(R,n)]).top(N=3000,lo=0,hi=11),key=lambda q:-q[0]); a=T[0]; b=next((q for q in T[1:] if not .3<q[1]/a[1]<3),None); return None if b is None else sorted([a,b],key=lambda q:q[1])
each=lambda t:np.array([float(exact("Weibull",[(*q[:4],1.)],t[1],t[2])) for q in R])
r=np.random.default_rng([281228,80]); n=(base*3000).astype(int)
start=None
for want in(-1e-3,-3e-4,-1e-4,-3e-5,-1e-5,-4e-6,-2e-6,1e-4,1e-5):
    c=(start if start is not None else n).copy(); ok=False
    for it in range(30):
        t=tops(c); P=each(t[1])-each(t[0]); v=float(P@c); top=abs(t[0][0])
        if abs(v-want)<.5*abs(want): ok=True; break
        if abs(v)>.5: i=int(np.argmax(abs(P)*c)); c[i]+=int(np.clip(round(-v/P[i]),-c[i]//5,c[i]//5)); continue
        got=None                                    # small moves of three rows that take v to what is wanted
        for lim in(40,150,600):
            A,B=np.meshgrid(np.arange(-lim,lim+1),np.arange(-lim,lim+1))
            for _ in range(60):
                i,j,k=r.choice(len(n),3,replace=False); w=v+A*P[i]+B*P[j]; K=np.round((want-w)/P[k]); z=abs(w+K*P[k]-want); z[abs(K)>lim]=9e9; x=np.unravel_index(np.argmin(z),z.shape)
                if z[x]<.2*abs(want): got=(i,A[x],j,B[x],k,int(K[x])); break
            if got: break
        if got is None: break
        c[got[0]]+=got[1]; c[got[2]]+=got[3]; c[got[4]]+=got[5]
        if (c<1).any(): break
    if abs(v)<.01: start=c.copy()
    if not ok: print(want,"not tuned",v); continue
    xl,xr,tl,tr=[np.array(z,float) for z in list(zip(*R))[:4]]
    for nm in("Weibull","Gumbel"):
        D=getattr(sp,nm); f=(lambda z:z) if nm=="Weibull" else (lambda z:np.where(z>0,np.log(np.where(z>0,z,1)),-INF)); kw=dict(xl=f(xl),xr=f(xr),tl=f(tl),tr=f(tr),n=c); m=D.fit(**kw,solve=True); rows=[(*q,float(v)) for q,v in zip(zip(*(kw[z] for z in("xl","xr","tl","tr"))),c)]
        val=[float(exact(nm,rows,*level(nm,p))) for p in [m.params]+[o.params for o in m.solution.optima]]; low=max(val)-val[0]
        w="WRONG" if m.maximum=="verified" and low>m.maximum_gap+1e-9 else "right"; cnt[nm,m.maximum,w]+=1; print(f"{nm}: larger shape less smaller {v:.2e}, value -{top:.0f} | fit {m.maximum} gap {m.maximum_gap}, shape {m.params.tolist()}, below the best listed {low:.2e} {w}",[o.below_best for o in m.solution.optima],flush=True)
print(cnt)
