"""Fresh data sets (seeds not used before): the search's own number, the proven count, the loop's count."""
from core4 import *; from make import groups,mixed; from many import lp
import warnings,time,surpyval as sp; from multiprocessing import Pool; from collections import Counter
from surpyval.univariate.parametric.fitters._curve_count import _first
from surpyval.univariate.parametric.fitters._one_curve import curve_of, member_at
def job(a):
    kind,seed=a; r=np.random.default_rng([kind,seed,int(sys.argv[4]) if len(sys.argv)>4 else 424242]); d0=None
    while d0 is None: d0=lp(r) if kind==2 else (mixed if kind else groups)(r)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); np.seterr(all="ignore")
        try:
            t0=time.perf_counter(); m=sp.Weibull.fit(**d0); t1=time.perf_counter(); before=m.solution.n_optima; q=m.solution.count_optima(); t2=time.perf_counter()
            m._ensure_surv_data(); cu=curve_of(m.dist,m.surv_data); near=[member_at(cu,p)[0] for p in [m.params,*(q_.params for q_ in m.other_peaks)]]; e=_first(cu,near)
        except Exception as x: return kind,seed,"no fit",str(x)[:50]
        if isinstance(e,str): return kind,seed,"no ends",e
        t3=time.perf_counter(); d=D3(d0); lo=e[0] if e[0]>0 else 1e-3; x,g,dg,f,i,j=window(d,v_of(lo*d.S/cu.wide),v_of(e[1]*d.S/cu.wide)); c=Count(d,x[i],x[j]); n,how=c.run(); t4=time.perf_counter()
        return kind,seed,"counted",dict(proven=(q.how,q.number),before=before,peaks=(n+(g[i]>0)*1-(g[j]>0)*1)/2,how=how,tried=c.tried,used=c.used+len(x),ms=(1e3*(t1-t0),1e3*(t2-t1),1e3*(t4-t3)),rows=d.rows,data=d0)
if __name__=="__main__":
    k=int(sys.argv[1]); A=[(k,s) for s in range(int(sys.argv[2]),int(sys.argv[3]))]
    with Pool(4) as P: R=P.map(job,A,chunksize=4)
    pickle.dump(R,open(f"hold_{k}.pkl","wb")); C=[r[3] for r in R if r[2]=="counted"]; print(k,len(R),Counter(r[2]+(": "+r[3] if r[2]=="no ends" else "") for r in R))
    ex=[c for c in C if c["proven"][0]=="exactly"]; print("  proven",Counter(c["proven"] for c in C)); print("  loop:",Counter((c["how"],"right" if c["peaks"]==c["proven"][1] else "WRONG") for c in ex),"| the search's own number:",Counter("right" if c["before"]==c["proven"][1] else "fewer" if c["before"]<c["proven"][1] else "more" for c in ex)); print("  ms fit/proven/loop",np.median([c["ms"] for c in ex],0).round(0),"evaluations",np.percentile([c["used"] for c in ex],[50,95,100]),"lines",Counter(len(c["tried"]) for c in ex))
    for c in [c for c in ex if c["peaks"]!=c["proven"][1]][:8]:
        print("   wrong",c["proven"],c["peaks"],c["how"],c["tried"][:3])
