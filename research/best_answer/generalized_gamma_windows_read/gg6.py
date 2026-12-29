import sys,importlib.util,pickle,time,numpy as np,warnings; warnings.simplefilter("ignore")
sp_=importlib.util.spec_from_file_location("gg1","../gg1.py"); G=importlib.util.module_from_spec(sp_); sp_.loader.exec_module(G); import surpyval as sp
if sys.argv[1]=="why":
    from surpyval.univariate.parametric.fitters import windowed_generalized_gamma as W
    x,kw,_=G.data(63); print("rows",x.tolist(),kw["c"].tolist(),kw["t"].tolist()); d=sp.SurpyvalData(x if (kw["c"]==2).any() else x[:,0],**kw); print("best law",W.best_law(sp.GeneralizedGamma,d)); print("highest seen",W.highest_seen(sp.GeneralizedGamma,d))
if sys.argv[1]=="units":
    end=time.time()+float(sys.argv[2])
    for s in range(int(sys.argv[3]),400,2):
        if time.time()>end: break
        a,ta,_=G.fit(s); x,kw,_=G.data(s); n0=int((kw.get("n",np.ones(len(x)))*(kw["c"]==0)).sum())
        for u in(1e-6,1e6):
            b,tb,_=G.fit(s,u); v=b[2]+n0*np.log(u) if np.isfinite(b[2]) else np.nan
            if a[0]!=b[0] or abs(v-a[2])>1e-5: print(s,"%g"%u,a[0],a[2],"| unit:",b[0],v,"%.0f %.0f s"%(ta,tb),flush=True)
    print("units done to",s)
if sys.argv[1]=="time":
    for s in (94,97,95,112,141,98,63,76,85): o,t,_=G.fit(s); print(s,"%.1f s"%t,o[0],o[2],flush=True)
