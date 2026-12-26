import json,sys,collections,numpy as np,glob
from surpyval.univariate.parametric import _negative_binomial_windows as nbw
C=collections.Counter(); inf=np.inf
for i in (0,1):
    H,D=json.load(open(f"h{i}.json")),json.load(open(f"d{i}.json"))
    for j,(h,d) in enumerate(zip(H,D)):
        assert h["x"]==d["x"] and h["t"]==d["t"]
        key=("err" if "err" in d else d["max"], "err" if "err" in h else h["max"], h.get("ck")); C[key]+=1
        x,c,n=(np.array(h[k],float) for k in "xcn"); t=np.array(h["t"],float); lo=t[:,0]; hi=t[:,1]-1
        first=np.where(c==0,x-1,np.where(c==1,x,lo)); last=np.where(c==1,hi,x-1)
        R=nbw._Rows(first,last,lo,hi,n); trivial=np.all(first==lo) or np.all(last==hi)
        if "err" in h:
            C["refused; theorem 16 applies" if trivial else "refused; not theorem 16"]+=1
            if not trivial: print(i,j,"REFUSED",h["err"][:120],"| dev:",d.get("err","fit")[:60])
            continue
        if trivial: print(i,j,"fitted though theorem 16 applies",h["max"],h["w"][:1])
        if "ll" in d:
            z=h["ll"]-d["ll"]; C["ll same" if z==0 else "ll higher" if z>0 else "ll lower"]+=1
            if z<-1e-9: print(i,j,"LOWER",z)
            if h["p"]!=d["p"] and abs(z)<1e-9: C["params differ, same ll"]+=1
            if d["max"]!=h["max"]: print(i,j,"status",d["max"],"->",h["max"],"ck",h["ck"],h["w"][:1])
        best=-inf
        U,V=[a.ravel() for a in np.meshgrid(np.linspace(-40,9,99),-np.exp(np.linspace(-30,3.4,90)))]
        val=np.concatenate([R.at(U[k:k+500],V[k:k+500])[0] for k in range(0,U.size,500)]); val=np.where(np.isnan(val),-inf,val)
        for k in np.argsort(-val)[:3]:
            u,lv,su,sv=U[k],np.log(-V[k]),.5,.4
            for _ in range(28):
                a,b=[q.ravel() for q in np.meshgrid(u+su*np.linspace(-1,1,7),lv+sv*np.linspace(-1,1,7))]
                w=np.nan_to_num(R.at(a,-np.exp(b))[0],nan=-inf); m=int(np.argmax(w)); u,lv=a[m],b[m]
                su*=.62;sv*=.62; best=max(best,float(w[m]))
        ex=best-h["ll"]
        C[(h["ck"],"search above by >1e-6" if ex>1e-6 else "not above")]+=1
        if ex>1e-6: print(i,j,h["max"],h["ck"],"search is higher by",ex)
        if h["ck"]!="proven" and h["max"]!="no finite maximum": print(i,j,h["max"],h["ck"],"not proven; edges",max(e.log_likelihood for e in nbw.edges(R))-h["ll"],h["p"])
for k,v in sorted(C.items(),key=str): print(v,k)
