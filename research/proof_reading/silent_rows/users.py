#  that a user wrote, with and without units running at age 0: label, parameters, likelihood.
import sys,json,copy,warnings,numpy as np,autograd.numpy as anp,surpyval as sp
from surpyval.univariate import regression as R
W=type(sp.Weibull); G=type(sp.Gamma); LN=type(sp.LogNormal); N=type(sp.Normal); E=type(sp.Exponential)
class Plain(W): "nothing changed"
class Jump(W):
    def Hf(self,x,alpha,beta): return .2+super().Hf(x,alpha,beta)
class PlainN(N): pass
class PlainLN(LN): pass
class PlainG(G): pass
class PlainE(E): pass
def reg(base,name="Mine",**kw):
    m=copy.copy(base); m.__class__=type(name,(type(base),),dict(__module__="mine",**kw)); return m
def hf_jump(self,x,Z,*p): return .1+super(type(self),self).Hf(x,Z,*p)
fitters={"Weibull sub":(Plain("Weibull"),0),"Jump":(Jump("Weibull"),0),"Normal sub":(PlainN("Normal"),0),"LogNormal sub":(PlainLN("LogNormal"),0),"Gamma sub":(PlainG("Gamma"),0),"Exponential sub":(PlainE("Exponential"),0)}
for k in ("WeibullPH","WeibullAFT","WeibullPO","WeibullAH","GammaPH","LogNormalAFT","ExponentialPH","WeibullDistributional","NormalAFT"):
    if hasattr(sp,k): fitters["own class on "+k]=(reg(getattr(sp,k)),1)
for k,F in (("PH",sp.PH),("AFT",sp.AFT),("PO",sp.PO),("AH",sp.AH),("Distributional",sp.Distributional)):
    for l in ("Weibull sub","Jump","Gamma sub"):
        try: fitters[f"{k}({l})"]=(F(fitters[l][0]),1)
        except Exception as e: fitters[f"{k}({l})"]=(str(e)[:80],2)
out=[]
def data(seed,i,kind):
    r=np.random.default_rng([seed,i,sorted(KINDS).index(kind)]); n=int(r.integers(10,30))
    x=5*r.weibull(r.choice([.6,1.5,3]),n)+1e-3; c=(r.random(n)<.25).astype(int); c[0]=0; Z=r.normal(size=(n,1))
    if kind=="alike": x[:]=4.; c[:]=0
    if kind=="one failure": c[:]=1; c[int(np.argmin(x))]=0
    if kind=="last fails": c[:]=1; c[int(np.argmax(x))]=0
    if kind=="end of watch": x=np.minimum(x,3.); c[:]=0
    if kind=="small": x=x*1e-6
    if kind=="large": x=x*1e6
    k=int(r.integers(1,4)); z=r.normal(size=(k,1))
    if kind!="no zeros": x,c,Z=np.r_[x,np.zeros(k)],np.r_[c,np.ones(k,int)],np.r_[Z,z]
    return x,c,Z
KINDS=["ordinary","alike","one failure","last fails","end of watch","small","large","no zeros"]
a,b=int(sys.argv[4]),int(sys.argv[5])
for nm,(f,rg) in list(fitters.items())[a::b]:
  for kind in KINDS:
    for i in range(int(sys.argv[2])):
        x,c,Z=data(int(sys.argv[1]),i,kind)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                if rg==2: raise ValueError(f)
                m=f.fit(x,Z=Z,c=c) if rg else f.fit(x,c=c)
                out.append([nm,kind,i,m.maximum,float(m.neg_ll()),[float(v) for v in m.params],sorted(str(v.message)[:90] for v in w)])
            except Exception as e: out.append([nm,kind,i,type(e).__name__,None,None,str(e)[:140]])
json.dump(out,open(sys.argv[3],"w"))
