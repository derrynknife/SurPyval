"""Peaks as the turning of an arrow. Rows without overflow; third slopes by the chain of real differences not needed: G' is exact."""
import sys; sys.path.insert(0,"/tmp/claude-0/s/079033832122/scratchpad/eq")
import numpy as np, pickle, glob
inf=np.inf
class D:
    def __init__(s,d):
        x=np.array(d["x"],float); c=np.array(d["c"]); m=len(x); n=np.array(d.get("n",d.get("w",np.ones(m))),float)
        l=np.array(d.get("tl",np.zeros(m)),float); r=np.array(d.get("tr",np.full(m,inf)),float)
        ages=np.concatenate([x,l,r]); ages=ages[(ages>0)&np.isfinite(ages)]; lo,hi=np.log(ages.min()),np.log(ages.max())
        s.mid,s.S=.5*(lo+hi),max(.5*(hi-lo),1e-12); s.rows=m
        T=lambda t:(np.log(t)-s.mid)/s.S if (t>0 and np.isfinite(t)) else (-inf if t<=0 else inf)
        pairs={}; ex={}   # log-likelihood = sum of weights * pieces; pieces: 'S'(a,b) = -(z_b - z_a), 'L'(a,b)=log(1-exp(-(z_b-z_a)))
        def add(kind,a,b,w):
            if a<b: pairs[kind,a,b]=pairs.get((kind,a,b),0)+w
        for xi,ci,ni,li,ri in zip(x,c,n,l,r):
            a,b,t=T(li),T(ri),T(xi)
            if ci==-1: p,q=a,t
            elif ci==1: p,q=t,b
            else: p=q=t
            if p>a: add("S",a,p,ni)
            if ci==0: ex[t]=ex.get(t,0)+ni
            elif q<inf: add("L",p,q,ni)
            if b<inf: add("L",a,b,-ni)
        pairs={k:w for k,w in pairs.items() if w!=0}
        s.kind=np.array([k[0]=="L" for k in pairs]); s.a=np.array([k[1] for k in pairs]); s.b=np.array([k[2] for k in pairs]); s.w=np.array(list(pairs.values()),float)
        s.et=np.array(list(ex)); s.en=np.array(list(ex.values()),float); s.N,s.NX=s.en.sum(),(s.en*s.et).sum(); s.tot=n.sum()
        s.A=np.isfinite(s.a)[:,None]; s.ta=np.where(s.A[:,0],s.a,0)[:,None]; s.tb=s.b[:,None]; s.K=s.kind[:,None]; s.W=s.w[:,None]
    def all(s,f,b):
        """l, l_f, l_b, l_ff, l_fb, l_bb; f = log rate at the middle age, b = shape * half the spread of the log ages"""
        f=np.asarray(f); b=np.asarray(b); cap=690.
        Eb=f+b*s.tb; over=Eb.real>cap; zb=np.exp(np.where(over,0,Eb)); za=np.where(s.A,np.exp(np.where(over,0,f+b*s.ta)),0)
        w=zb*np.where(s.A,-np.expm1(-b*(s.tb-s.ta)),1); w1=s.tb*zb-s.ta*za; w2=s.tb**2*zb-s.ta**2*za
        big=w.real>cap; dead=s.K&(over|big); W=np.where(dead,1.,w)
        em=np.expm1(np.where(s.K,W,1.)); e=np.where(dead,0,1/em); e2=np.where(dead,0,(em+1)/em**2)
        lo=np.where(dead,0,np.log(-np.expm1(-np.where(s.K,W,1.))))
        Lf=w*e; Lb=w1*e
        out=[np.where(s.K,lo,-w),np.where(s.K,Lf,-w),np.where(s.K,Lb,-w1),np.where(s.K,w*e-w*w*e2,-w),np.where(s.K,w1*e-w*w1*e2,-w1),np.where(s.K,w2*e-w1*w1*e2,-w2)]
        out=[(s.W*np.where(over&~s.K,-1e300,np.where(over,0,o))).sum(0) for o in out]
        if s.N:
            t=s.et[:,None]; z=s.en[:,None]*np.exp(np.minimum((f+b*t).real,cap)+1j*(f+b*t).imag if np.iscomplexobj(f+b*t) else np.minimum(f+b*t,cap))
            out[0]=out[0]+s.N*f+s.N*np.log(b)+b*s.NX-z.sum(0); out[1]=out[1]+s.N-z.sum(0); out[2]=out[2]+s.N/b+s.NX-(t*z).sum(0); out[3]=out[3]-z.sum(0); out[4]=out[4]-(t*z).sum(0); out[5]=out[5]-s.N/b**2-(t*t*z).sum(0)
        return out
    def real(s,b):
        b=np.asarray(b,float); lo,hi=-60.-b,8.+b
        for _ in range(60):
            m=.5*(lo+hi); up=s.all(m,b)[1]>0; lo=np.where(up,m,lo); hi=np.where(up,hi,m)
        f=.5*(lo+hi)
        for _ in range(2):
            q=s.all(f,b); g=f-q[1]/q[3]; f=np.where(np.isfinite(g)&(np.abs(g-f)<1),g,f)
        return f
    def newton(s,f,b,k):
        st=0
        for _ in range(k): q=s.all(f,b); st=q[1]/q[3]; f=f-st
        s.last=np.abs(st); return f
    def G(s,f,b):
        """slope of the best log-likelihood in b, and the slope of that"""
        q=s.all(f,b); return q[2],q[5]-q[4]**2/q[3]
# v: b = log(1 + e^v), like e^v for small shapes and v for large ones
def shape(v):
    big=np.real(v)>40; e=np.exp(np.where(big,0,v)); return np.where(big,v,np.log1p(e) if np.isrealobj(v) else np.log(1+e))
def dshape(v):
    big=np.real(v)>40; return np.where(big,1.,1/(1+np.exp(-np.where(big,0,v))))
def v_of(b): return b+np.log(-np.expm1(-b))
def line(d,x,high,steps=None):
    """G and dG/dv on x + i high"""
    steps=steps or max(2,int(np.ceil(high/.2))); f=d.real(shape(x)).astype(complex); f0=f; ok=np.ones(len(x),bool)
    for k in range(1,steps+1):
        v=x+1j*high*k/steps; b=shape(v)
        if k>1: f,f0=2*f-f0,f
        f=d.newton(f,b,5); ok&=(d.last<1e-6)
    g,dg=d.G(f,b); return g,dg*dshape(v),f,ok
def turns(z): return -np.angle(z[1:]/z[:-1])/np.pi
