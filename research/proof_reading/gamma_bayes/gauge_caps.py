import sys,warnings; warnings.simplefilter("ignore")
C=float(sys.argv[1]); S=sys.argv[2]
exec(open(S+"/r/research/proof_reading/gamma_bayes/posteriors.py").read().split("for s in range(72)")[0].replace("int(sys.argv[1])","0"))
import surpyval; 
if C>0:
    old=GammaProcess._censored_fit.__func__
    def fit(cls,dt,dy,zero,res,s,verify=True):
        a,b,g,m=old(cls,dt,dy,zero,res,s,verify)
        if not verify:
            if not (np.isfinite(a) and np.isfinite(b)): a,b=cls._start(dt[~zero],dy[~zero])
            f=max(1.,a*np.mean(dt)/C); a,b=a/f,b/f
        return a,b,g,m
    GammaProcess._censored_fit=classmethod(fit)
print("==",surpyval.__file__.split("/")[-3],"cap",C)
for s in range(72):
    x,y,i,Z,kind,rate,b=case(s)
    if kind!="coarse" or Z is not None: continue
    try: m=GammaProcess.fit(x,y,i,100.,y0=0.,gauge=2.,rounding="floor"); print(s,m.maximum,"%.4g %.4g %.7g"%(m.alpha,m.beta,m.neg_ll()),end="; ")
    except Exception as e: print(s,"RAISES",end="; ")
print()
