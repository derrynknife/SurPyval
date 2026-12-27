"""The same rows by another checkout."""
import sys,json,numpy as np,surpyval as sp,warnings; from surpyval.multivariate import AMH,Clayton,Frank,Gumbel,Joe; warnings.simplefilter("ignore"); fams={"Clayton":Clayton,"Gumbel":Gumbel,"Frank":Frank,"Joe":Joe,"AMH":AMH}; o=np.ones(1); out=[]
for k in range(1,5):
    for r in json.load(open(f"{sys.argv[1]}_{k}.json")):
        c=fams[r[0]] if r[2]==0 else fams[r[0]].rotated(r[2]); ms=[(sp.Weibull if t=="W" else sp.Gompertz).from_params(p) for t,p in zip(r[4],r[5])]; kn=np.ones(1,bool)
        dm=[c._prepare_dim(m,o*p[0],np.array([q]),o*p[1],o*p[2],o*(w[0] if w[0]>0 else -np.inf),o*w[1]) for m,p,q,w in zip(ms,r[6],r[3],r[7])]
        ends=[]
        for m,p,q,w in zip(ms,r[6],r[3],r[7]):
            v=[p[0]] if q!=2 else [p[1],p[2]]; v+=[t for t in w if 0<t<np.inf]; ends.append(float(min(min(float(m.ff(t)),float(m.sf(t))) for t in v)))
        with np.errstate(all="ignore"): g=float(c._pair_loglik([r[1]],*dm,kn)[0])
        out.append([g,bool(kn[0]),ends])
json.dump(out,open(sys.argv[2],"w"))
