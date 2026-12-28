"""The prototype beside the independent search: proto.py N."""
import sys,time,warnings,collections as C,numpy as np,mpmath as mp,surpyval as sp; sys.path[:0]=["mp","/home/user/wt-mp/research/best_answer/solved_many_peaks"]; from cases import case; from ref import Curve,exact,level; from solver import solve; warnings.simplefilter("ignore"); cnt=C.Counter(); T=0
for i in range(int(sys.argv[1]),int(sys.argv[2])):
    law,rows,R=case(i); xl,xr,tl,tr,n=(np.array(v,float) for v in zip(*rows))
    try: d=sp.SurpyvalData(xl=xl,xr=xr,tl=tl,tr=tr,n=n.astype(int))
    except Exception as e: cnt["data "+type(e).__name__+str(e)[:50]]+=1; continue
    t=time.time()
    try: g=solve(getattr(sp,law),d)
    except Exception as e: cnt["solver "+type(e).__name__]+=1; print(R,repr(e)[:150]); continue
    T=max(T,time.time()-t); top=Curve(law,rows).top(N=2500)
    if g.why or not g.best: cnt["no answer: "+(g.why or "none")]+=1; 
    if not g.best: continue
    b,k=level(law,g.best[0].params); v=float(exact(law,rows,b,k)); q=top[0]; w=float(exact(law,rows,q[1],q[2])); e=1e-9*max(1,abs(v)); s="value off" if abs(v-g.best[0].log_likelihood)>e else "ok"; f="MISSED" if w>v+1.1e-6+e else "finds less" if w<v-1e-6-e else "same"; cnt[s,f,"edge" if q[3] else ""]+=1
    if s!="ok" or f!="same": print(R,s,f,"solver",v,g.best[0].log_likelihood,g.best[0].params,"search",w,q[1],g.why)
print(cnt,"slowest",T)
