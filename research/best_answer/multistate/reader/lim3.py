"""As lim2.py, the causes named in the first or the last window, or one in each."""
import sys; sys.argv=["x"]; src=open("lim2.py").read().split("for s in range(12)")[0]; exec(src)
for s in range(8):
  r=np.random.default_rng(33000+s); T=5*r.weibull(2.,40); w=np.minimum(np.floor(T/2).astype(int),3)
  for where in ("first","last","apart","a two"):
    W=[];E=[];N=[]; top=w.max()
    for j in np.unique(w):
        k=int((w==j).sum()); qa=qb=0
        if where=="first" and j==0 or where=="last" and j==top: qa,qb=2,1
        if where=="apart": qa,qb=(2,0) if j==0 else (0,1) if j==top else (0,0)
        if where=="a two": qa,qb=(1,1) if j==top else (1,0)
        qa=min(qa,k); qb=min(qb,k-qa)
        for lab,m in (("a",qa),("b",qb),(None,k-qa-qb)):
            if m: W.append([2*j,2*j+2]);E.append(lab);N.append(m)
    if not {"a","b"}<=set(E): continue
    a=fit(W,E,N,sp.Weibull)
    b=None
    if real: P.at_a_limit=lambda *a:False; b=fit(W,E,N,sp.Weibull); P.at_a_limit=real
    print(s,where,a,"" if a==b or not real else ("LIFTED",b),flush=True)
