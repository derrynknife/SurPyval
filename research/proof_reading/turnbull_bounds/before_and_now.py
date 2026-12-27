import re,sys; src=open(sys.argv[1]).read()
src=src.split("        ran+=1;")[0]+"""        now=np.asarray(M.greenwood); was=np.asarray(sp.Turnbull._compute_var(est,M.r,M.d)); f=np.isfinite(now)&np.isfinite(was)&(was>0)
        T.setdefault(est,[]).extend((now[f]/was[f]).tolist()); U.setdefault(est,[]).extend((M.R[f]).tolist()); Q[est]=Q.get(est,0)+int(np.sum(np.isfinite(now)!=np.isfinite(was)))
"""
T={};U={};Q={}; exec(src)
for e in T:
    a,b=np.array(T[e]),np.array(U[e]); z=a<1-1e-6; print(e,"steps",a.size,"smaller than before",z.sum(),"least ratio",a.min(),"at S",b[a.argmin()],"smaller with S>.05:",(z&(b>.05)).sum(),"least there",a[b>.05].min(),"undefined changed",Q[e])
