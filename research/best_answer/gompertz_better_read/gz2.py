# weights, a user's init, a held coefficient; samples of gz1 (seeds as there) whose dev fit ended nowhere
import warnings; warnings.simplefilter("ignore")
import sys; sys.argv=["",'9','G','/dev/null','0']
import numpy as np, surpyval as sp; exec(open("gz1.py").read())
for s,nm in((1,"PH"),(24,"AFT"),(39,"AFT"),(41,"PH"),(53,"AFT"),(60,"AFT"),(63,"AFT"),(1070,"AFT"),(1083,"PH")):
    x,Z,d,f=data(s); F=getattr(sp,nm)(sp.Gompertz); n=len(Z); r=np.random.default_rng(s); N=r.integers(1,4,n); g=lambda **k:(lambda q:(round(q.neg_ll(),6),q.maximum,np.round(q.params,5).tolist()))(F.fit(**k))
    a=g(x=x,Z=Z,fixed=f,**d); q=F.fit(x,Z=Z,fixed=f,**d); print(s,nm,f,a)
    for t,k in(("init",dict(init=np.array(q.params)*1.3)),("far init",dict(init=np.r_[1e-3,1e-3,np.zeros(len(q.params)-2)])),("n",dict(n=N)),("w=n",dict(w=N.astype(float))),("center",dict(center=True)),("unit 1e3",None)):
        try:
            if k is None:
                e={u:(v*1e3 if u in("tl","tr") else v) for u,v in d.items()}; b=g(x=np.asarray(x)*1e3,Z=Z,fixed=f,**e)
            else: b=g(x=x,Z=Z,fixed=f,**d,**k)
            print("    ",t,b)
        except Exception as e: print("    ",t,repr(e)[:110])
