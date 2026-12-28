"""Where the prototype gives no answer: is there an ordinary highest peak all the same? And what is slow."""
import sys,time,warnings,collections as C,numpy as np,surpyval as sp; sys.path[:0]=["mp","/home/user/wt-mp/research/best_answer/solved_many_peaks"]; from cases import case; from ref import Curve; from solver import solve,best_limit; warnings.simplefilter("ignore"); cnt=C.Counter()
for i in range(int(sys.argv[1]),int(sys.argv[2])):
    law,rows,R=case(i); xl,xr,tl,tr,n=(np.array(v,float) for v in zip(*rows)); d=sp.SurpyvalData(xl=xl,xr=xr,tl=tl,tr=tr,n=n.astype(int)); t=time.time(); g=solve(getattr(sp,law),d); t=time.time()-t
    if t>5: print("SLOW",round(t,1),R,g.why,g.looks,rows,flush=True)
    if g.best or g.why.startswith("not a law"): continue
    L=best_limit(getattr(sp,law),d); q=Curve(law,rows).top(N=2500); lim=None if L is None else L.log_likelihood; k="edge" if q[0][3] else "inside"
    above=lim is not None and q[0][0]>lim+1e-6*max(1,abs(lim)); cnt[g.why[:28],k,"above the limit" if above else "limit none" if lim is None else ""]+=1
    if above or (k=="inside" and g.why.startswith("there is")): print(R,g.why[:28],"top",q[0],"limit",lim,"second",q[1:2])
print(cnt)
