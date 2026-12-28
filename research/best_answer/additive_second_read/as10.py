import warnings,pickle,re
src=open("../as9.py").read(); a=src.index("def data(s)"); b=src.index("def best(k)")
import numpy as np,surpyval as sp; exec(src[a:b])
for s,nm,init in((93,"Gompertz",[0.2338,0.0035,-0.0004,0.0193]),(109,"Gompertz",[1e-3,0.0508,-0.0508]),(165,"Gompertz",None),(337,"Weibull",[26.7544,127.5544,.5914,-.5484]),(337,"Weibull",[26.,5.,.0,.0])):
    x,Z,d,lim=data(s); D=getattr(sp,nm)
    for tag,i in(("plain",None),("from init",init)):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            m=sp.AH(D).fit(x,Z=Z,**d,**({} if i is None else {"init":i}))
        P=np.asarray(m.params); k=m.k_dist if hasattr(m,"k_dist") else len(P)-Z.shape[1]
        print("==",s,nm,tag,"-ll %.6f"%m.neg_ll(),P.round(5).tolist(),m.maximum,m.maximum_exists,"| outside support:",m.model._outside_support(m.data,P) if hasattr(m.model,"_outside_support") else sp.AH(D)._outside_support(m.data,P))
        print("  ",[l for l in repr(m).splitlines() if l.startswith("Maximum")],[str(j.message)[:60]+"..."+str(j.message)[150:330] for j in w])
        if i is None: 
            # own likelihood by hand, right (and left) truncated
            pass
        H=lambda t:np.asarray(D.Hf(t,*P[:k]),float)+t*(Z@np.nan_to_num(P[k:])); h=np.asarray(D.hf(x,*P[:k]),float)+Z@np.nan_to_num(P[k:]); tl=d.get("tl",np.zeros(len(x))); tr=d["tr"]*np.ones(len(x))
        print("   by hand -ll",-(np.log(h)-H(x)-np.log(np.exp(-H(tl))-np.exp(-H(tr)))).sum(),"min h",h.min(),"least hazard on (0,tr)",min((np.asarray(D.hf(np.linspace(1e-9,t,400),*P[:k]))+z@np.nan_to_num(P[k:])).min() for t,z in zip(tr,Z)))
