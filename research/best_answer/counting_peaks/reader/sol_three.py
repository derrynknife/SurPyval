exec(open("sol_one.py").read().split('show("KM"')[0])
m=sp.KaplanMeier.fit(X)
for f in ("check","compare","count_optima"):
    try: print(f,getattr(m.solution,f)())
    except Exception as e: print(f,type(e).__name__,str(e)[:200])
class Mine(type(sp.Weibull)): pass
show("own subclass",lambda:Mine("Weibull").fit(X))
m=sp.Weibull.fit(X); b=type(m).from_dict(json.loads(json.dumps(m.to_dict()))); show("saved plain",lambda:b)
print(b.solution.count_optima())
for w in (110,150,190): 
    s=sp.Weibull.fit(X,w=[w,2*w,w,w/2,w]).solution; print(w,s.gap,str(s).split("\n")[3])
s=sp.Weibull.fit([14,17,19,22,25,40],how="MPP",offset=True); print(s.optimizer, s.gamma, s.solution.optima, s.solution)
# weighted three peaks; print
# random consistency, seed 90017
rng=np.random.default_rng(90017); import collections; C=collections.Counter()
for k in range(400):
    m=int(rng.integers(2,8)); fam=["Weibull","LogNormal","LogLogistic","Normal","Logistic","Gumbel","GumbelLEV","Gamma","Gompertz","InverseGaussian","Exponential","Rayleigh"][k%12]
    c=rng.choice([-1,0,1,2],m,p=[.15,.5,.2,.15]); a=np.sort(rng.choice(np.arange(1,12),(m,2)),axis=1)+0.; a[:,1]+=.5
    x=np.where((c==2)[:,None],a,a[:,[0]]); tl=np.where(rng.random(m)<.4*(k%3>0),rng.uniform(0,.9)*a[:,0],0 if fam not in("Normal","Logistic","Gumbel","GumbelLEV") else -inf)
    tr=np.where(rng.random(m)<.4*(k%3==2),a[:,1]+rng.uniform(.5,9),inf)
    try: f=getattr(sp,fam).fit(x if (c==2).any() else x[:,0],c=c,tl=tl,tr=tr)
    except Exception as e: C["refused "+type(e).__name__]+=1; continue
    s=f.solution; q=s.count_optima(); C[(s.status,q.how,s.exists)]+=1
    str(s); 
    if q.how in("exactly","at most") and len(s.optima)!=1: print("!!",k,fam,q,s.optima)
    if q.how=="exactly" and s.exists is not True: print("??",k,fam,q,s.exists)
    if s.exists is False and q.how=="exactly": print("XX",k)
    if q.how in("exactly","at most") and s.status=="unverified": print("unv",k,fam,q,s.exists,s.optima)
    try:
        t=s.compare(5.)
    except Exception as e:
        if type(e).__name__!="NotAvailable": print("cmp",k,fam,type(e).__name__,e)
print(C)
