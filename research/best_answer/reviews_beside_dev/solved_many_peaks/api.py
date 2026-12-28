"""fit(..., solve=True) beside the independent search, 50 digits and the default fit: api.py FROM TO [w]"""
import sys,time,json,warnings,numpy as np,surpyval as sp; sys.path[:0]=["mp"]; from cases import case; from ref import Curve,exact,level
W="w" in sys.argv
def go(f):
    t=time.time()
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        try: m=f(); return m,None,sorted({str(q.message)[:300] for q in ws if issubclass(q.category,UserWarning)}),time.time()-t
        except Exception as e: return None,type(e).__name__+": "+str(e)[:230],[],time.time()-t
for i in range(int(sys.argv[1]),int(sys.argv[2])):
    law,rows,R=case(i); D=getattr(sp,law); xl,xr,tl,tr,n=(np.array(v,float) for v in zip(*rows)); kw=dict(xl=xl,xr=xr,tl=tl,tr=tr,n=n.astype(int)); sc=1.; r=np.random.default_rng([281228,51,i])
    if W: kw["w"]=np.full(len(xl),2.5) if i%3==0 else r.uniform(.2,3,len(xl)); sw=kw["w"]/1.; rr=[(*q[:4],q[4]*v) for q,v in zip(rows,sw)]
    else: rr=rows
    m,e,ws,t=go(lambda:D.fit(**kw,solve=True)); s,e2,w2,t2=go(lambda:D.fit(**kw)); R["rows"]=R.pop("m"); R.update(t=t,t2=t2,err=e,err2=e2,warn=ws)
    c=Curve(law,rr); T=c.top(N=2500); R["top"]=max([float(exact(law,rr,q[1],q[2])) for q in T[:4]]+[-np.inf]); R["edge"]=bool(T[0][3]) if T else None
    for k,f in(("m",m),("s",s)):
        if f is not None: R[k]=dict(p=[float(v) for v in f.params],mx=f.maximum,gap=f.maximum_gap,op=str(f.optimizer),ll=float(-f.neg_ll()),v=float(exact(law,rr,*level(law,f.params))) if f.params[-1]>0 and np.all(np.isfinite(f.params)) else None)
    print(json.dumps(R,default=float),flush=True)
