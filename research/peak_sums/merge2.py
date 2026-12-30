"""Data next to the switch from two peaks to one. Family 1: the switch is at exactly 30 failed of 32 (proven). Family 2: a row's weight at which a peak and a dip meet, found by Newton."""
from ovals import *
np.seterr(all="ignore"); warnings.simplefilter("ignore")
def tops(d,a=-3.5,b=25.):
    o=Ovals(d); r=sorted(o.solve(a,b)); s=np.sign(d.GG(np.array([a]))[0][0]); return len(r[(0 if s>0 else 1)::2]),o.why,o.used,o.n
def fam1(gap):
    f=30+gap; d=D3(dict(x=[4,4,2,2],c=[-1,1,-1,1],w=[f,32-f,10,10],tl=[0.,0,1,1])); return tops(d)
def meet(seed):
    r=np.random.default_rng([31,seed]); y=np.r_[np.linspace(-3.5,8,300),np.linspace(8.2,25,100)]
    while True:
        d0=lp(r)
        if d0 is None: continue
        n0=np.array(d0["n"],float); base={k:v for k,v in d0.items() if k!="n"}
        def D_(z,k): w=n0.copy(); w[k]*=1+z; return D3(dict(base,w=w))
        def lev(d): g,dg,_=d.GG(y); return np.flatnonzero(np.diff(np.sign(g))),g,dg
        z0,_,_=lev(D_(0,0))
        if len(z0)!=3: continue
        for k in r.permutation(len(n0)):
            lo=0.; hi=None
            for z in (.1,.3,1,3,10,30):
                if len(lev(D_(z,k))[0])==1: hi=z; break
                if len(lev(D_(z,k))[0])!=3: break
                lo=z
            if hi is None: continue
            for _ in range(7):
                m=.5*(lo+hi)
                if len(lev(D_(m,k))[0])==3: lo=m
                else: hi=m
            zz,g,dg=lev(D_(lo,k)); 
            if len(zz)!=3: continue
            i=int(np.argmin(np.diff(y[zz]))); v=.5*(y[zz[i]]+y[zz[i+1]]); z=lo; good=False
            for _ in range(60):
                F=lambda v,z: (lambda q:np.array([q[0][0],q[1][0]]))(D_(z,k).GG(np.array([v]))); h=1e-5; q=F(v,z); J=np.column_stack([(F(v+h,z)-F(v-h,z))/2/h,(F(v,z+h)-F(v,z-h))/2/h]); st=np.linalg.solve(J,q); st*=min(1,.05/max(abs(st[0]),1e-300)); v-=st[0]; z-=st[1]
                if abs(st).max()<1e-13: good=True; break
            if (good or abs(st).max()<1e-10) and lo*.9-.01<z<hi*1.1+.01: return seed,k,z,v,base,n0
def run(seed):
    t=time.perf_counter(); seed,k,z,v,base,n0=meet(seed); out=[]
    for gap in (1e-2,1e-4,1e-6,1e-8):
        for side in (-1,1):
            w=n0.copy(); w[k]*=1+z; w[k]*=1+side*gap; d0=dict(base,w=w); n,why,used,ov=tops(D3(d0))
            try: m=sp.Weibull.fit(**d0); s=m.solution.n_optima; q=m.solution.count_optima(); q=f"{q.how} {q.number}"
            except Exception as e: s,q=None,type(e).__name__
            out.append((gap,2 if side<0 else 1,n,bool(why),used,ov,q,s))
    return out
if __name__=="__main__":
    print("family 1: gap, two or one expected, loop"); print([(g,(2 if g>0 else 1),fam1(g)[0],fam1(g)[1][:1],fam1(g)[2]) for g in (1e-2,-1e-2,1e-4,-1e-4,1e-6,-1e-6,1e-8,-1e-8,1e-10,-1e-10)])
    with Pool(4) as P: R=sum(P.map(run,range(int(sys.argv[1]),int(sys.argv[2])),chunksize=1),[])
    for gap in (1e-2,1e-4,1e-6,1e-8):
        for want in (2,1): q=[r for r in R if r[0]==gap and r[1]==want]; print("gap",gap,"truth",want,"| sums",dict(Counter((r[2],"cannot tell" if r[3] else "sure") for r in q)),"points",np.median([r[4] for r in q]),"| proven",dict(Counter(r[6] for r in q)),"| search",dict(Counter(r[7] for r in q)))
