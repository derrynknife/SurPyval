from sweep import *
from s5h import *
from surpyval import ml
import inspect
for kind in("L","R"):
    A,B,Z=rows(kind,n=60)
    fs=[ml.RandomSurvivalForest.fit(Z=Z,random_state=3,n_trees=25,**d) for d in(A,B)]
    for q in [k for k in dir(fs[0]) if "oob" in k or "importance" in k or "score" in k or "brier" in k]:
        v=[]
        for m in fs:
            try:
                w=getattr(m,q); w=w(**({"random_state":1} if callable(w) and "random_state" in inspect.signature(w).parameters else {})) if callable(w) else w; v.append(flat(w if isinstance(w,(dict,pd.DataFrame)) or not hasattr(w,"__dict__") else vars(w)))
            except Exception as e: v.append(repr(e)[:120])
        same=isinstance(v[0],str) and isinstance(v[1],str) or (not isinstance(v[0],str) and not isinstance(v[1],str) and v[0].shape==v[1].shape and np.allclose(v[0],v[1],equal_nan=True,atol=1e-5))
        print("forest",q,kind,"same" if same else "DIFFERS",v[0] if isinstance(v[0],str) else v[0][:4],"" if same else v[1] if isinstance(v[1],str) else v[1][:4],flush=True)
    A,B,Z=rows(kind,n=40); z=Z[:,:1]
    for nm in("WeibullPH","LogNormalAFT","WeibullPO","WeibullAH","WeibullDistributional","WeibullMixtureCure","RoystonParmarPH"):
        r=[]
        for d in(A,B):
            try: r.append(getattr(sp,nm).fit(d["x"],Z=z,**X_(d)))
            except Exception as e: r.append(repr(e)[:160])
        if any(isinstance(q,str) for q in r): print(nm,kind,"fit refused",[q if isinstance(q,str) else "FITS" for q in r],flush=True); continue
        a,b=r
        for q in("summary","aic","bic","aic_c","concordance","standard_errors","likelihood_ratio_test"):
            v=[]
            for m in(a,b):
                try: v.append(flat((lambda w:w if isinstance(w,(dict,pd.DataFrame,float,tuple,np.ndarray)) or np.isscalar(w) else vars(w))(getattr(m,q)())))
                except Exception as e: v.append(repr(e)[:90])
            same=(isinstance(v[0],str) and isinstance(v[1],str)) or (not isinstance(v[0],str) and not isinstance(v[1],str) and v[0].shape==v[1].shape and np.allclose(v[0],v[1],equal_nan=True,rtol=1e-3,atol=1e-4))
            if not same: print(nm,q,kind,"DIFFERS",v[0][:90] if isinstance(v[0],str) else v[0][:5],v[1][:90] if isinstance(v[1],str) else v[1][:5],flush=True)
    # frames, items and the data object itself
    df=pd.DataFrame({**A,"z":z[:,0]}); m=sp.WeibullPH.fit_from_df(df,x_col="x",Z_cols=["z"],c_col="c",**{q+"_col":q for q in("tl","tr") if q in A}); print("fit_from_df",kind,abs(m.neg_ll()-sp.WeibullPH.fit(B["x"],Z=z,**X_(B)).neg_ll())<1e-7)
    d=sp.SurpyvalData(**A); m=sp.Weibull.fit(d) ; print("SurpyvalData",kind,abs(m.neg_ll()-sp.Weibull.fit(**B).neg_ll())<1e-7)
    print("print counts:",[l for l in str(m).splitlines() if "nits" in l][:1],[l for l in str(sp.Weibull.fit(**B)).splitlines() if "nits" in l][:1])
