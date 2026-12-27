import sys; s=int(sys.argv[1]); sys.argv=["g1.py","0","0","/dev/null","0"]; exec(open("g1.py").read())
from surpyval.univariate.regression import _fit_skeleton as F
o=F._back_from_a_limit; opt=[0]
def b(v,ways,start,arr):
    t=time.process_time(); W=ways(); print("ways",len(W),round(time.process_time()-t,1),"s")
    def A(st):
        t=time.process_time(); r=arr(st); print("   one search",round(time.process_time()-t,1),"s from",st,None if r is None else (r.maximum,r.res.fun)); return r
    r=o(v,lambda:W,start,A); return r
F._back_from_a_limit=b
j=F.judge_search
def J(*a,**k):
    t=time.process_time(); r=j(*a,**k); d=time.process_time()-t
    if d>1: print("     judge_search",round(d,1),r.maximum,a[1].fun,getattr(a[1],"nit",None),getattr(a[1],"nfev",None),a[1].x)
    return r
F.judge_search=J
k,d=K[s%len(K)]; x,c,w,tl,tr,Z=sample(s); t=time.process_time()
m=getattr(sp,k)(getattr(sp,d)).fit(x,Z=Z,c=c,n=w,tl=tl,tr=tr); print(s,k,d,m.neg_ll(),m.maximum,round(time.process_time()-t,1)); print(x.tolist(),c.tolist(),w.tolist(),tl.tolist(),tr.tolist(),Z.tolist())
