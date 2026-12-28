import sys; sys.argv=["x","1","0"]; exec(open("../wt/cw/own.py").read().split("for s in range(N):")[0]); from surpyval.univariate.regression.proportional_hazards._curve_variance import cumulative_hazard_se as CS
r=np.random.default_rng(9); worst=0; k=sk=0; dif=0
for s in range(500):
    M=int(r.integers(6,13)); i=[];xl=[];xr=[];c=[];Z=[];w=[]
    for u in range(M):
        t=0 if r.random()<.7 else int(r.integers(0,3)); parts=int(r.integers(1,4)); wu=round(float(np.exp(r.normal()*r.choice([0,1]))),3)
        for q in range(parts):
            e=t+int(r.integers(1,5)); i.append(u);xl.append(t);xr.append(e);Z.append([round(float(r.normal()),2)]);w.append(wu if r.random()<.8 else round(wu*1.5,3)); c.append(1 if q<parts-1 else int(r.random()<.25)); t=e
    i,xl,xr,c,Z,w=map(np.array,(i,xl,xr,c,Z,w)); xl=xl.astype(float);xr=xr.astype(float); meth=str(r.choice(["efron","breslow"]))
    try: m=sp.CoxPH.fit_tvc(i,xl,xr,c,Z,w=w,tie_method=meth); b=np.asarray(m.params,float); pr=m._curve_parts(None)
    except Exception as ex: sk+=1; continue
    ts,H,B,a,F,D,cv,I,U=own(xr,Z,c,np.ones(len(i)),w,xl,meth,b)
    if np.abs(b).max()>8 or np.linalg.cond(I)>1e6 or np.abs(w@U).max()>1e-6: sk+=1; continue
    G=(np.unique(i)[:,None]==i)*1.; z0=r.normal(size=1); qv=z0*H[:,None]-B; V=np.exp(2*z0@b)*(((G@(a+D@qv.T))**2).sum(0)+cv); ce=np.asarray(m._center())
    try: se=CS(pr,ts,np.tile(z0,(len(ts),1)),np.full(len(ts),(z0-ce)@b),ce,np.asarray(m.covariance()))
    except Exception as ex: print(type(ex).__name__,ex); break
    # (the model may hold its rows in another order: only V counts)
    e=np.max(np.abs(se**2-V)/np.maximum(V,1e-12)); worst=max(worst,e); k+=1; dif+=e>1e-6
print("fit_tvc",k,"skipped",sk,"worst",worst,"bad",dif)
