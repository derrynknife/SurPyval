import json,numpy as np
from surpyval.univariate.parametric import _negative_binomial_windows as nbw
import surpyval as sp
inf=np.inf; big=[]; n_=0
for i in (0,1):
    H,D=json.load(open(f"h{i}.json")),json.load(open(f"d{i}.json"))
    for j,(h,d) in enumerate(zip(H,D)):
        if "err" in h: continue
        x,c,n=(np.array(h[k],float) for k in "xcn"); t=np.array(h["t"],float); lo=t[:,0]; hi=t[:,1]-1
        R=nbw._Rows(np.where(c==0,x-1,np.where(c==1,x,lo)),np.where(c==1,hi,x-1),lo,hi,n)
        U,V=[a.ravel() for a in np.meshgrid(np.linspace(-40,12,105),-np.exp(np.linspace(-34,3.6,95)))]
        val=np.concatenate([R.at(U[k:k+500],V[k:k+500])[0] for k in range(0,U.size,500)]); val=np.where(np.isnan(val),-inf,val)
        best=(-inf,0,0)
        for k in np.argsort(-val)[:3]:
            u,lv,su,sv=U[k],np.log(-V[k]),.5,.4
            for _ in range(28):
                a,b=[q.ravel() for q in np.meshgrid(u+su*np.linspace(-1,1,7),lv+sv*np.linspace(-1,1,7))]
                w=np.nan_to_num(R.at(a,-np.exp(b))[0],nan=-inf); m=int(np.argmax(w)); u,lv=a[m],b[m]; su*=.62;sv*=.62
                if w[m]>best[0]: best=(float(w[m]),float(u),float(-np.exp(lv)))
        E=max(nbw.edges(R),key=lambda e:e.log_likelihood)
        if h["max"]=="no finite maximum":
            n_+=1; big.append((best[0]-E.log_likelihood,i,j))
        if (h["max"]=="no finite maximum" and (best[0]-E.log_likelihood>1e-9 or h["ck"]=="proven" or best[0]-h["ll"]>.05)) or (h["max"]!="no finite maximum" and h["ck"]!="proven"):
            print(i,j,h["max"],h["ck"],"dev",d.get("max",d.get("err","")[:40]),"fit",h["ll"],"p",h["p"],"\n   search",best,"\n   edge",E,"\n  ",[q[:200] for q in h["w"]])
            print("   data",json.dumps({k:h[k] for k in "xcnt"}).replace("Infinity","inf"))
print("no finite maximum:",n_,"largest search minus edge",sorted(big)[-3:])
