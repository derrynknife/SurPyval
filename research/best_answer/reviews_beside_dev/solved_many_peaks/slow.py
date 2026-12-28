import sys,time,warnings; sys.path[:0]=["mp","/home/user/wt-mp/research/best_answer/solved_many_peaks"]; from cases import case; from ref import *; import surpyval as sp; from solver import solve,best_limit; warnings.simplefilter("ignore")
law,rows,R=case(356); T=Curve(law,rows).top(N=6000); print([(float(q[0]),float(q[1]),float(q[2]),q[3]) for q in T[:3]],"exact",exact(law,rows,T[0][1],T[0][2]))
def D(rows): xl,xr,tl,tr,n=(np.array(v,float) for v in zip(*rows)); return sp.SurpyvalData(xl=xl,xr=xr,tl=tl,tr=tr,n=n.astype(int))
print(best_limit(sp.Weibull,D(rows))); f=sp.Weibull.fit(D(rows)); print("fit",f.params,-f.neg_ll(),f.maximum)
for m in(2000,20000):
    t=time.time(); g=solve(sp.Weibull,D(rows),most=m); print(m,g.why,g.looks,g.rounds,round(time.time()-t,1),"s")
for i in(91,196):
    law,rows,R=case(i); q=Curve(law,rows).top(N=3000)[0]; print(i,float(q[0]),mp.nstr(exact(law,rows,q[1],q[2],80),12))
