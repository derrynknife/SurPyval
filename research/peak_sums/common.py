from hold import *; from hold import _first
def three_ways(d0,find=True):
    """proven count, loop count, times; d0 may hold weights w"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); np.seterr(all="ignore"); t0=time.perf_counter(); m=sp.Weibull.fit(**d0); t1=time.perf_counter(); before=m.solution.n_optima; q=m.solution.count_optima(); t2=time.perf_counter(); m._ensure_surv_data(); cu=curve_of(m.dist,m.surv_data); near=[member_at(cu,p)[0] for p in [m.params,*(q_.params for q_ in m.other_peaks)]]; e=_first(cu,near)
        if isinstance(e,str): return None
        t3=time.perf_counter(); d=D3(d0); lo=e[0] if e[0]>0 else 1e-3; x,g,dg,f,i,j=window(d,v_of(lo*d.S/cu.wide),v_of(e[1]*d.S/cu.wide)); c=Count(d,x[i],x[j]); n,how=c.run(); t4=time.perf_counter()
        return dict(proven=(q.how,q.number,q.why[:60] if q.how!="exactly" else ""),search=before,loop=(n+(g[i]>0)*1-(g[j]>0)*1)/2,how=how,tried=c.tried,points=c.used+len(x),ms=(1e3*(t1-t0),1e3*(t2-t1),1e3*(t4-t3)),m=m)
