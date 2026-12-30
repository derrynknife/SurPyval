"""The same ovals with as many digits as it takes: 30, 60, 120, ... until every oval settles."""
import mpmath as mp, time, sys, warnings
import numpy as np
class M:
    def __init__(s,x,c,w,tl,tr=None):
        m=len(x); tr=tr or [None]*m; mpf=mp.mpf; X=[mpf(q) for q in x]; L=[mpf(q) for q in tl]; R=[None if q is None or q==float("inf") else mpf(q) for q in tr]
        ages=[q for q in X+L+[r for r in R if r] if q>0]; lo,hi=mp.log(min(ages)),mp.log(max(ages)); s.mid,s.S=(lo+hi)/2,(hi-lo)/2; T=lambda t:(mp.log(t)-s.mid)/s.S
        s.p=[]; s.ex=[]
        for xi,ci,wi,l,r in zip(X,c,w,L,R):
            wi=mpf(wi); a=None if l==0 else T(l); b=None if r is None else T(r); t=T(xi); p,q=(a,t) if ci==-1 else (t,b) if ci==1 else (t,t)
            if ci>=0: s.p.append((0,a,t,wi))
            if ci==0: s.ex.append((t,wi))
            elif q is not None: s.p.append((1,p,q,wi))
            if b is not None: s.p.append((1,a,b,-wi))
        s.tot=sum(mpf(q) for q in w)
    def slopes(s,f,b):
        o=[mp.mpc(0)]*5
        for k,a,t,w in s.p:
            z=mp.exp(f+b*t); y=mp.mpc(0) if a is None else mp.exp(f+b*a); a=0 if a is None else a; W=z-y; W1=t*z-a*y; W2=t*t*z-a*a*y
            if k: em=mp.expm1(W); e=1/em; e2=(em+1)/em**2; q=(W*e,W1*e,W*e-W*W*e2,W1*e-W*W1*e2,W2*e-W1*W1*e2)
            else: q=(-W,-W1,-W,-W1,-W2)
            o=[u+w*v for u,v in zip(o,q)]
        for t,w in s.ex: o[0]+=w; o[1]+=w*(1/b+t); o[4]-=w/b**2
        return o
    def G(s,f,v):
        b=mp.log(1+mp.exp(v)); 
        for _ in range(60):
            q=s.slopes(f,b); st=q[0]/q[2]; f-=st
            if abs(st)<mp.mpf(10)**(-mp.mp.dps*.55): break
        q=s.slopes(f,b); f-=q[0]/q[2]; q=s.slopes(f,b); j=1/(1+mp.exp(-v)); g=q[1]; dg=q[4]-q[3]**2/q[2]; return f,b*g,(b*dg+g)*j
    def oval(s,a,b,h,f0):
        mid,half=(a+b)/2,(b-a)/2; u=mp.asinh(h/half); N=8; last=None; low=None
        while N<=256:
            t=t1=mp.mpf(0); f=f0
            for k in range(N):
                w=u+mp.j*mp.pi*(k+mp.mpf(.5))/N; y=mp.cosh(w); f,g,dg=s.G(f,mid+half*y); low=abs(g) if low is None else min(low,abs(g)); q=dg/g*half*mp.sinh(w)*mp.j; t+=q.imag/N; t1+=(y*q).imag/N
            if low<s.tot*mp.mpf(10)**(-mp.mp.dps*.8): return "noise"
            n=int(mp.nint(t))
            if last is not None and abs(t-n)<1e-6 and abs(last-n)<1e-2: return n,mid+half*(t1/n if n else 0)
            last=t; N*=2
        return None
    def solve(s,a,b,f0,deep=0):
        for h in ((b-a)*mp.mpf(".4"),(b-a)*mp.mpf(".15")):
            o=s.oval(a,b,min(h,mp.mpf(".5")),f0)
            if o is not None: break
        if o=="noise": raise ArithmeticError
        if o and o[0]==0: return []
        if o and o[0]==1: return [o[1]] if a<=o[1]<b else []
        m=a+(b-a)*mp.mpf(".47"); return s.solve(a,m,f0)+s.solve(m,b,f0)
def count(make,a,b):
    for dps in (30,60,120,240):
        mp.mp.dps=dps; d=make(); b0=mp.log(1+mp.exp((mp.mpf(a)+b)/2)); f=mp.findroot(lambda f:d.slopes(f,b0)[0].real,(mp.mpf(-3),mp.mpf(3)),solver="anderson",verify=False,maxsteps=200)
        try: r=d.solve(mp.mpf(a),mp.mpf(b),f); return dps,r
        except ArithmeticError: continue
    return dps,None
if __name__=="__main__":
    for gap in ("1e-6","1e-10","1e-14","1e-20","1e-30"):
        for sg in (1,-1):
            t=time.time(); dps,r=count(lambda:M([4,4,2,2],[-1,1,-1,1],[30+sg*mp.mpf(gap),2-sg*mp.mpf(gap),10,10],[0,0,1,1]),-1.3,1.21); print("failed 30 %s %s of 32: digits %d, flat points %s, peaks %s, true %d, spread of the flat points %s, %.1fs"%("+-"[sg<0],gap,dps,len(r) if r is not None else None,(len(r)+1)//2 if r is not None else None,2 if sg>0 else 1,mp.nstr(max(r)-min(r),3) if r else "",time.time()-t),flush=True)
