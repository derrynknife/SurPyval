"""Ovals split until each holds one level point or none. One alone is real, since the others come in pairs; its place is a sum too."""
from sums import *; from hold import _first
class Ovals:
    def __init__(s,d): s.d=d; s.used=0; s.n=0; s.why=[]
    def oval(s,a,b,high):
        """number inside and mean place, or None where it does not settle"""
        L=b-a; N=max(16,int(4*L/high/2)); last=None; top=max(512,16*N)
        while N<=top:
            r=sums(s.d,a,b,high,N,2); s.used+=N
            if isinstance(r,str): return r
            if r is None or not np.isfinite(r).all(): return None
            n=round(float(r[0]))
            if last is not None and abs(r[0]-n)<1e-4 and abs(last-n)<.05: s.n+=1; return n,.5*(a+b)+.5*(b-a)*(r[1]/n if n else 0)
            last=float(r[0]); N*=2
        return None
    def solve(s,a,b,depth=0):
        if s.used>60000: s.why.append(("too much work",round(a,6),round(b,6))) if len(s.why)<3 else None; return []
        if b-a<1e-7: s.why.append(("too close",round(a,6))); return []
        for high in (min(.5,.4*(b-a)),min(.2,.15*(b-a))):
            o=s.oval(a,b,high)
            if o is not None and not isinstance(o,str): break
        if isinstance(o,str): s.why.append(("within rounding",round(a,6),round(b,6))); return []
        if o is not None and o[0]==0: return []
        if o is not None and o[0]==1:
            v=polish_real(s.d,o[1]); return [v] if v is not None and a<=v<b else ([] if v is not None else s.cut(a,b,depth))
        return s.cut(a,b,depth)
    def cut(s,a,b,depth): 
        # long ranges are cut near their start, where the peaks are
        m=a+(8. if b-a>24 else .47*(b-a)); return s.solve(a,m,depth+1)+s.solve(m,b,depth+1)
def polish_real(d,v):
    x=np.array([v]); 
    for _ in range(30):
        g,dg,_=d.GG(x); st=g[0]/dg[0]
        if not np.isfinite(st): return None
        x=x-np.clip(st,-.2,.2)
        if abs(st)<1e-13: break
    return float(x[0]) if abs(st)<1e-9 and abs(x[0]-v)<.02+.02*abs(v) else None
def job(a):
    kind,seed=a; r=np.random.default_rng([kind,seed,int(sys.argv[4])]); d0=None
    while d0 is None: d0=lp(r) if kind==2 else (mixed if kind else groups)(r)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); np.seterr(all="ignore")
        try: m=sp.Weibull.fit(**d0); t0=time.perf_counter(); q=m.solution.count_optima(); tp=1e3*(time.perf_counter()-t0); m._ensure_surv_data(); cu=curve_of(m.dist,m.surv_data); pk=[m.params,*(q_.params for q_ in m.other_peaks)]; e=_first(cu,[member_at(cu,p)[0] for p in pk])
        except Exception as x: return "no fit",str(x)[:40]
        if isinstance(e,str) or q.how!="exactly": return "not proven",str(e)[:40]
        d=D3(d0); lo=e[0] if e[0]>0 else 1e-3; x,g,dg,f,i,j=window(d,v_of(lo*d.S/cu.wide),v_of(e[1]*d.S/cu.wide)); t=time.perf_counter(); o=Ovals(d); r=np.array(sorted(o.solve(x[i],x[j]))); ms=1e3*(time.perf_counter()-t)
        top=r[(0 if g[i]>0 else 1)::2]; off=max((min(abs(p[1]*d.S-shape(u))/shape(u) for p in pk) for u in top),default=0); return "open" if o.why else "done",(kind,seed),q.number,len(top),o.n,o.used,ms,tp,off,o.why[:2],round(x[j],1)
if __name__=="__main__":
    A=[(int(sys.argv[1]),s) for s in range(int(sys.argv[2]),int(sys.argv[3]))]
    with Pool(4) as P: R=P.map(job,A,chunksize=2)
    D_=[r for r in R if r[0] in("done","open")]; print("kind",sys.argv[1],Counter(r[0] for r in R),"right",sum(r[2]==r[3] for r in D_),"of",len(D_),"by peaks",Counter(r[2] for r in D_)); print("  ovals",np.percentile([r[4] for r in D_],[50,95,100]),"points",np.percentile([r[5] for r in D_],[50,95,100]),"ms",np.percentile([r[6] for r in D_],[50,95,100]).round(0),"proven count ms",np.percentile([r[7] for r in D_],[50,95,100]).round(0),"place off by at most",f"{max(r[8] for r in D_ if r[2]==r[3]):.1e}")
    for r in [r for r in D_ if r[2]!=r[3] or r[0]=="open"][:6]: print("  ",r)
