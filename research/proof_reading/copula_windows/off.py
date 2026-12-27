import numpy as np,surpyval as sp,warnings; src=open("both.py").read(); i0=src.index("for i in range(84):"); pre=src[:i0].replace("import surpyval.multivariate as MM; ",""); body=src[i0:src.index("    n+=1")]
exec(pre); warnings.simplefilter("ignore")
for want in (74,28,30,76):
    exec(body.replace("range(84)",f"({want},)").replace("res.append((m.maximum,float(m.neg_ll()),","res.append((m.maximum,float(m.neg_ll()),[np.round(q.params,4).tolist()+[round(float(q.gamma),5)] for q in m.margins],"))
    print(want,f.name,how,"smallest x",x.min(0),"smallest entry",[float(np.min(t[:,d,0][np.isfinite(t[:,d,0])])) for d in (0,1)]); [print("   ",r) for r in res]
