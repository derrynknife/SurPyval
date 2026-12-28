# logs each second search of find_mode: its height beside the first's, and both spreads
import os,json,numpy as np
from surpyval.bayes.engines import grid as G
real=G._scaled_search; last={}
F=open(os.environ["BLOG"]+"."+str(os.getpid()),"a"); cur={"t":""}
def spy(lp,starts,unit,gradient=None):
    r=real(lp,starts,unit,gradient)
    p=last.get("m")
    if len(starts)==1 and p is not None and starts[0] is p[0]:
        d=r[2]-p[2]; tol=1e-9*max(1.,abs(p[2])); a,b=np.sqrt(np.diag(p[1])),np.sqrt(np.diag(r[1]))
        with np.errstate(all="ignore"): g=G.hessian(lambda u: lp(np.atleast_2d(u)*b),r[0]/b,np.full(b.size,1e-2)); 
        e=-np.linalg.eigvalsh((g+g.T)/2) if np.all(np.isfinite(g)) else [np.nan]
        F.write(json.dumps(dict(t=os.environ.get("PYTEST_CURRENT_TEST",""),h=p[2],d=d,old=bool(d>=0),new=bool(d>=-tol),first=a.tolist(),second=b.tolist(),curv=[float(min(e)),float(max(e))]))+"\n"); F.flush(); last["m"]=None
    else: last["m"]=r
    return r
G._scaled_search=spy
