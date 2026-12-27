import warnings; warnings.simplefilter("ignore")
import json,sys,numpy as np,pandas as pd,surpyval as sp
src=open("t.py").read(); exec(src[src.index("n=24"):src.index("D=[")])
F=["dose.case_when([(dose=='4','3')])","load+dose.map(lambda q:q)","site.case_when([(site=='c','b')])","dose.case_when([(dose=='4','3')]):load","C(site.map(lambda q:q))+load","dose.where(dose!='4','3')","dose.map(lambda q:'3' if q=='4' else q)+site.apply(lambda q:q)","dose + load","own + load","dose.apply(str)"]
if sys.argv[1]=="save":
    out={}
    for f in F:
        try: m=sp.WeibullPH.fit_from_df(frame(),x_col="t",formula=f); out[f]=dict(d=json.loads(json.dumps(m.to_dict())),p=np.asarray(m.sf(5.,frame().head(3))).tolist(),k=len(m.params))
        except Exception as e: out[f]=repr(e)[:100]
    json.dump(out,open(sys.argv[2],"w"))
else:
    S_=json.load(open(sys.argv[2])); print("saved",sys.argv[2],"read on",pd.__version__,sp.__file__.split("/")[-3])
    for f,v in S_.items():
        if isinstance(v,str): print("   not saved",f,v[:80]); continue
        try: m=sp.from_dict(v["d"]); p=np.asarray(m.sf(5.,frame().head(3))); print("   ","same" if np.allclose(p,v["p"]) else "OTHERWISE",f,v["k"],"" if np.allclose(p,v["p"]) else (p,v["p"]))
        except Exception as e: print("    REFUSED",f,v["k"],repr(e)[:170])
