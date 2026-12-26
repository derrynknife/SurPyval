"""ParametricPanelMultiState: the same."""
import sys,json,time,warnings,numpy as np,surpyval as sp
seed,a,b=map(int,sys.argv[2:5]); out=[]; ILL=[("a","b"),("a","d"),("b","d")]
for i in range(a,b):
    r=np.random.default_rng([seed,i]); clock=["forward","reset"][i%2]; law=[sp.Weibull,sp.LogNormal,sp.LogLogistic][i%3]; paths=[]; startb=r.random()<.35; once=r.random()<.5
    for _ in range(int(r.integers(5,16))):
        ts=[2.5*r.weibull(r.choice([.6,1.5]))]; p=r.random()<.6; end=ts[0]+2*r.weibull(1.5)
        if startb and r.random()<.5: q="".join("b" if v<2*r.weibull(1.)+.3 or v==0 else "d" for v in range(5)); q=q[:q.index("d")+1] if "d" in q else q
        elif once and r.random()<.25: q="ad"
        else: q="".join("a" if v<ts[0] else "b" if p and v<end else "d" for v in range(5)); q=q[:q.index("d")+1] if "d" in q else q
        paths.append(q)
    x=[t for p in paths for t in range(len(p))]; I=[k for k,p in enumerate(paths) for _ in p]; t0=time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=sp.ParametricPanelMultiState.fit(x,list("".join(paths)),i=I,transitions=ILL,dist=law,clock=clock); rec=[m.maximum,float(m.neg_ll()),[[float(v) for v in m.models[t].params] for t in ILL]]
        except Exception as e: rec=[type(e).__name__,None,str(e)[:150]]
    out.append([i,clock+" "+law.name,*rec,[str(v.message)[:330] for v in w if "fewer than" not in str(v.message)],time.time()-t0,paths])
json.dump(out,open(sys.argv[1],"w"))
