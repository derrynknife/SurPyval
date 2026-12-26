import warnings,json,time,numpy as np
import efr_case as q
for name in ("5 W-gamma all","5 W-gamma-Z","5 CR","34 W-lognormal last"):
    f=[c for n,c in q.cases if n.startswith(name)][0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); t=time.time(); m=f(); t=time.time()-t
    print("##",name,m.maximum,m.maximum_exists,round(t,1),"s"); print("\n".join(l for l in repr(m).split("\n") if "axim" in l or "local" in l) or "   (the printout does not say local)")
    k=m.maximum_check(); print("  ",k.status,k.maximum_exists,getattr(k,"theorem",""),"|",getattr(k,"why","")[:160])
    nm=[n for n in m.parameter_names]; 
    for n in nm[:2]+nm[-1:]+(["coef_0"] if "coef_0" in nm else []):
        for me in ("wald","lr"):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                try: v=np.round(m.param_cb(n,method=me),4).tolist()
                except Exception as e: v="! "+str(e)[:150]
            print("  ",n,me,v,[str(z.message)[:90] for z in w][:2])
    d=type(m).from_dict(json.loads(json.dumps(m.to_dict()))); print("   restored",d.maximum,d.maximum_exists)
