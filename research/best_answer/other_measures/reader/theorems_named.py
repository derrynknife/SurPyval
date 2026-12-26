# does a claim name a theorem whose hypotheses the data and options do not meet? the hypotheses as the page states them
import sys,time,warnings,collections,re,numpy as np,surpyval as sp
warnings.simplefilter("ignore"); np.seterr(all="ignore"); rng=np.random.default_rng([25,int(sys.argv[1])]); t0=time.time(); C=collections.Counter(); bad=collections.defaultdict(list)
LOGS=["Weibull","LogNormal","LogLogistic"]; SEVEN=LOGS+["Normal","Logistic","Gumbel","GumbelLEV"]; ONE=["Exponential","Rayleigh"]
OTHER=["Gamma","Uniform","InverseGaussian","BirnbaumSaunders","Beta","Gompertz","ExpoWeibull"]
i=0
while time.time()-t0<52:
    nm=(SEVEN+ONE*3+OTHER)[rng.integers(20)]; d=getattr(sp,nm); how=["MPS","MSE","MOM"][rng.integers(3)]; k=int(rng.integers(1,6))
    x=np.sort(rng.integers(1,7,k)).astype(float); 
    if rng.random()<.1 and nm in ONE+["Normal","Uniform"]: x[0]=0.
    if nm=="Beta": x=x/8
    c=np.zeros(k,int) if how=="MOM" or rng.random()<.5 else rng.choice([0,0,1,-1],k)
    kw={}; 
    if rng.random()<.35 and nm not in ["Normal","Logistic","Gumbel","GumbelLEV","Uniform","Beta"]: kw["offset"]=True
    if how=="MPS" and rng.random()<.3 and nm!="Beta": kw.update([dict(tl=.5),dict(tr=8.),dict(tl=.5,tr=8.)][rng.integers(3)])
    if rng.random()<.2: kw["fixed"]={list(d.param_map)[0]:float(rng.choice([1.,2.]))}
    try: m=d.fit(x,c=c,how=how,**kw); r=m.maximum_check(); e=m.maximum_exists
    except Exception as ex: C["refused",how]+=1; continue
    f=x[c==0]; A=np.unique(f); alone=not c.any(); left=x[c==-1]; right=x[c==1]; win="tl" in kw or "tr" in kw; off="offset" in kw; held="fixed" in kw
    def ok(t):
        if t in(4,5): return how=="MOM" and np.unique(x).size>1 and not held and off==(t==5) and nm in (LOGS+["Gamma"]+ONE if t==5 else SEVEN+ONE+["Gamma","Uniform","InverseGaussian","BirnbaumSaunders","Beta"])
        if t in(16,17,18,26): return how=="MSE" and not(off or held or win) and nm in {16:SEVEN,17:["Gamma"],18:SEVEN+ONE,26:ONE}[t] and (t!=26 or (x>0).all())
        if how!="MPS": return False
        if t==25: return nm in ONE and win and not off and not held and f.size>0
        if win: return False
        if t==6: return nm in SEVEN and not off and f.size>0
        if held: return False
        if t==7: return nm in SEVEN and not off and f.size>0
        if t==8: return nm in ONE and not off
        if t==9: return nm=="Uniform" and alone and A.size>1
        if t==10: return nm in ONE and off and A.size>1
        if t==11: return nm in LOGS and off and (f==A[0]).sum()>1 and not (left<A[0]).any()
        if t in(12,13,14,15):
            ages=np.unique(np.r_[A,min(A[0],left.min() if left.size else np.inf)]); return nm in LOGS and off and A.size>1 and ages.size>2 and not((f==A[0]).sum()>1 and not (left<A[0]).any())
        return False
    for role,name in(("theorem",getattr(r,"theorem","")),("exists",getattr(r,"exists_theorem",""))):
        for t in map(int,re.findall(r"\d+",name.split(":")[1])) if name else []:
            C[role,t]+=1
            if not ok(t): bad[how,nm if t not in(4,5,16,18) else "",t,role].append((nm,x.tolist(),c.tolist(),kw,r.status,e))
    C["read"]+=1
print({str(k):v for k,v in C.items()})
for k,v in bad.items(): print(k,len(v),v[0])
