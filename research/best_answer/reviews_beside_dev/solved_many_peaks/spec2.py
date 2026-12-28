import sys,time,warnings,numpy as np,surpyval as sp; sys.path[:0]=["mp","research/best_answer/solved_many_peaks"]; from samples import THREE,scales; from ref import Curve,exact,level; INF=np.inf; warnings.simplefilter("ignore"); print(sp.__file__[:22]); W=sp.Weibull
def rowsof(a): R=scales(2,40,1000); return [(*q[:4],float(q[4])*(a if j in(2,3) else 1.)) for j,q in enumerate(R)]
def tops(a):
    T=Curve("Weibull",rowsof(a)).top(N=5000,hi=12); T=sorted(T,reverse=True); u=T[0]; v=next((q for q in T[1:] if not .3<q[1]/u[1]<3),None); return sorted([u,v],key=lambda q:q[1]) if v else [u]
for a in(.2,.5,.8,1.,1.25,2.): print(a,[(float(q[0]),float(q[1])) for q in tops(a)])
lo,hi=.5,2.; f=lambda a:(lambda T:T[0][0]-T[1][0])(tops(a)); s=f(lo)>0
for _ in range(48):
    m=.5*(lo+hi)
    if (f(m)>0)==s: lo=m
    else: hi=m
R=rowsof(lo); T=tops(lo); print("level at",lo,[(float(q[0]),float(q[1])) for q in T]); xl,xr,tl,tr,n=(np.array(v,float) for v in zip(*R))
t=time.time(); m=W.fit(xl=xl,xr=xr,tl=tl,tr=tr,w=n,solve=True); print(m.params,m.maximum,m.maximum_gap,-m.neg_ll(),round(time.time()-t,1),"s"); print(m.solution.optima)
kw=dict(x=[4,7,9,12,15.],c=[0,-1,0,1,0],tr=20)
for nm in("log_sf","log_ff","log_df","sf","ff","df","Hf","hf"):
    old=getattr(W,nm); setattr(W,nm,(lambda o:lambda x,*p:o(x,*p)*1.05)(old))
    try:
        o=[]
        for k in(dict(solve=True),{}):
            try: q=W.fit(**kw,**k); o.append((q.params.round(5).tolist(),q.maximum,round(-q.neg_ll(),6),q.optimizer))
            except Exception as e: o.append(type(e).__name__+str(e)[:90])
        print("changed",nm,o)
    finally: delattr(W,nm)
