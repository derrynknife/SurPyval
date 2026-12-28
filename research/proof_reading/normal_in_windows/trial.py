"""docs/proofs/normal_direct_any: Lemma 1 on many log-concave laws, and the
climb of Theorem 2 as the page describes it, from starts far and near, on data
whose best answer is close to the edge k = 0 too. Own sums; seeds fixed first."""
import sys,collections,numpy as np
g,w=np.polynomial.legendre.leggauss(50)
def nodes(l,top,lo,hi):
    # panels about the top of a log-concave density with log l, wide enough
    def reach(sign,end):
        d=1e-9*(1+abs(top)); 
        while abs(d)<1e12:
            t=top+sign*d
            if (sign>0 and t>=end) or (sign<0 and t<=end): return end
            if l(t)<l(top)-45: return t
            d*=1.6
        return t
    a,b=reach(-1,lo),reach(1,hi); e=np.unique(np.r_[np.linspace(a,b,25),top+(b-top)*np.geomspace(1e-6,1,20) if b>top else top,top+(a-top)*np.geomspace(1e-6,1,20) if a<top else top])
    y=(e[:-1,None]+np.diff(e)[:,None]*(g+1)/2).ravel(); W=(np.diff(e)[:,None]*w/2).ravel(); return y,W
def law(h,k,lo,hi,near):
    top=np.clip(h/k,lo,hi); l=lambda y:h*(y-top)-.5*k*(y-top)*(y+top)
    y,W=nodes(l,top,lo,hi); p=W*np.exp(l(y)); Z=p.sum(); return y,p/Z,np.log(Z)+h*(top-near)-.5*k*(top-near)*(top+near)
def look(th,rows,second=True):
    f=0.; G=np.zeros(2); H=np.zeros((2,2))
    for y0,lo,hi,n in rows:
        y,p,A=law(*th,lo,hi,y0); T=np.c_[y-y0,-.5*(y-y0)*(y+y0)]; m=p@T; d=T-m; f+=n*A; G+=n*m; H+=n*(d.T*p)@d
    return f,G,H
def h_of(k,h,rows):
    for _ in range(200):
        f,G,H=look((h,k),rows); s=-G[0]/H[0,0]; lam2=G[0]**2/H[0,0]
        if lam2<1e-22: return h,f,G
        r=1.
        while look((h+r*s,k),rows)[0]>f-r*lam2/10 and r>1e-12: r/=2
        h+=r*s
    return h,f,G
def climb(th,rows,said):
    th=np.array(th,float); cut=False; f,G,H=look(th,rows)
    for step in range(400):
        s=-np.linalg.solve(H,G); lam2=-G@s
        if lam2<1e-20: return th,f,step,np.sqrt(max(lam2,0))
        r=1.
        if th[1]+s[1]<=0:
            if not cut:
                cut=True; k,h=th[1],th[0]; said["cut"]+=1
                for j in range(60):
                    k/=10; h,fh,Gh=h_of(k,h,rows)
                    if Gh[1]<0: break
                else: return th,f,-1,np.inf
                said["tenths",j+1]+=1
                if fh<f: th=np.array([h,k]); f,G,H=look(th,rows); continue
            r=.9*th[1]/-s[1]
        while True:
            new=th+r*s; q=look(new,rows)
            if q[0]<=f-r*lam2/10 or lam2<1e-14*(1+abs(f)): break
            r/=2
            if r<1e-13: return th,f,step,np.sqrt(lam2)
        th,(f,G,H)=new,q
    return th,f,-1,np.sqrt(lam2)
def has_best(rows):
    """Theorem 8 of `truncated`: by the edge, the laws e^(h y) cut to the windows."""
    lo=max([-np.inf]+[0 for r in rows if r[1]==-np.inf]); up=min([np.inf]+[0 for r in rows if r[2]==np.inf])
    if lo==0 and up==0: return True,None
    a,b=(1e-9 if lo==0 else -400.),(-1e-9 if up==0 else 400.)
    def slope(h): 
        s=0;m2=0
        for y0,l,u,n in rows:
            top=u if h>0 else l; e=lambda y:h*(y-top)
            if not np.isfinite(top): top=l if np.isfinite(l) else u
            y,W=nodes(e,top,l,u); p=W*np.exp(e(y)); p/=p.sum(); s+=n*(p@(y-y0)); m2+=n*(p@((y-y0)*(y+y0)))
        return s,m2
    if slope(a)[0]>0 or slope(b)[0]<0: return None,None
    for _ in range(70):
        c=.5*(a+b); 
        if slope(c)[0]>0: b=c
        else: a=c
    return slope(c)[1]>0,slope(c)[1]
if __name__=="__main__":
    part=int(sys.argv[1])
    # Lemma 1
    r=np.random.default_rng(1); worst=0
    for _ in range(4000 if part==0 else 0):
        kind=r.integers(3)
        if kind==0: h,k=r.normal()*5,10**r.uniform(-3,2); lo,hi=sorted(r.normal(size=2)*10**r.uniform(-1,1.5)); hi=hi if r.random()<.6 else np.inf; l=lambda y:h*y-k*y*y/2; top=np.clip(h/k,lo,hi)
        elif kind==1: lo,hi=0.,np.inf; top=0.; l=lambda y:-y
        else: a,b=10**r.uniform(-1,2,2); lo,hi=-np.inf,np.inf; top=0.; l=lambda y:np.where(y<0,a*y,-b*y)
        y,W=nodes(l,top,lo,hi); p=W*np.exp(l(y)-l(top)); p/=p.sum(); m=p@y; s=np.sqrt(p@(y-m)**2); z=(y-m)/s
        for a in np.tan(np.linspace(-1.57,1.57,60)):
            T=z*z+a*z; T=T-p@T; v=np.sqrt(p@T**2); worst=max(worst,p@np.abs(T)**3/v**3)
    print("Lemma 1: largest E|T|^3 / v^3 found %.2f, allowed 1620"%worst)
    n=collections.Counter(); far=0; edge=[]; steps=[]
    for s in range(part,400,4):
        r=np.random.default_rng([2495,s]); m=int(r.integers(2,9)); y=r.normal(size=m)*10**r.uniform(-1,1)+r.normal()*3; sd=np.std(y)+1e-9; side=r.integers(4,size=m) if s%2 else np.full(m,1+s//2%3)
        lo=np.where((side==1)|(side==3),y-sd*r.uniform(.05,3,m),-np.inf); hi=np.where((side==2)|(side==3),y+sd*r.uniform(.05,3,m),np.inf); rows=list(zip(y,lo,hi,r.integers(1,4,m).astype(float)))
        ok,by=has_best(rows)
        if ok is None: n["not told"]+=1; continue
        if not ok: n["no best"]+=1; continue
        ends=[]; import time; begun=time.time()
        for t in range(4):
            if time.time()-begun>20: n['time']+=1; break
            k0=10**r.uniform(-4,4)/sd**2; st=((y.mean()+sd*r.normal()*3)*k0,k0); said=collections.Counter()
            try: e=climb(st,rows,said)
            except Exception as x: n["numbers fail",type(x).__name__]+=1; continue
            ends.append(e); n.update(said)
        good=[e for e in ends if e[2]>=0 and e[3]<1e-6]; n["climbs"]+=len(ends); n["arrived"]+=len(good); steps+=[e[2] for e in good]
        if len(good)<len(ends): print("not there",s,by,[(e[2],e[3],e[0][1]*sd**2) for e in ends])
        if good:
            f=min(e[1] for e in good); far=max([far]+[e[1]-f for e in good]); edge.append(good[0][0][1]*sd**2)
    print(dict(n)); print("farthest apart in F",far,"most steps",max(steps or [0]),"smallest best k (in units of the spread)",sorted(edge)[:5])
