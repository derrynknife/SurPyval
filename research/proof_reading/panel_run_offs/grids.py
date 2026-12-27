import sys,json,numpy as np,surpyval as sp; from surpyval.multistate import _forward as F; r=np.random.default_rng(20462002); out=[]; frm,to=np.array([0,0,1]),np.array([1,2,2])
for i in range(400):
    ms=[sp.Weibull.from_params([10**r.uniform(-.5,1),10**r.uniform(-2,2.7)]) if r.random()<.7 else sp.LogNormal.from_params([r.uniform(-.5,1.5),10**r.uniform(-2,1.5)]) for _ in range(3)]
    def h(t,rate):
        with np.errstate(all="ignore"): return np.stack([(m.hf if rate else m.Hf)(t) for m in ms],1)
    try: n,l,w=F.refine(h,np.array([0.,1,2,3,4]),4.,1e-9,frm,to,3,1e-13,int(r.choice([300,1000,4096]))); out.append([n.tolist(),float(l),int(w)])
    except Exception as e: out.append([type(e).__name__])
json.dump(out,open(sys.argv[1],"w"))
