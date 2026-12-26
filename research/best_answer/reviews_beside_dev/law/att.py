"""Changed laws that might still count as SurPyval's own: is_own must be False for each, and nothing 'verified' or of the family's closed form."""
import copy,functools,numpy as np,warnings,types,surpyval as sp,pickle; warnings.simplefilter("ignore"); np.seterr(all="ignore")
from surpyval.utils.aliases import is_own,canonical_name
from surpyval.recurrent import CrowAMSAA,HPP,ChangePoint,EffortClock,CoxLewis
W,E,N=sp.Weibull,sp.Exponential,sp.Normal
class Call:
    def __init__(s,f): s.f=f
    def __call__(s,*a,**k): return s.f(*a,**k)
def on(o,wrap,names=("hf","Hf","sf","ff","df","log_df","log_sf","log_hf","log_ff"),s=.02):
    c=copy.copy(o)
    for n in names:
        if hasattr(o,n): setattr(c,n,wrap((lambda f:lambda x,r:f(x,r+s))(getattr(o,n))))
    return c
T={}
T["function on a copy"]=on(E,lambda f:f); T["partial on a copy"]=on(E,lambda f:functools.partial(f)); T["callable object on a copy"]=on(E,Call); T["np.vectorize on a copy"]=on(E,np.vectorize)
sub=type("Sub",(type(E),),{"__module__":"users"}); T["callable object on a subclass's object"]=on(sub("Sub"),Call)
c=copy.copy(E); c.parameter_names=["lam"]; c.bounds=((0,.05),); T["other name and range on a copy"]=c
c=copy.copy(E); c.bounds=((0,.05),); T["other range on a copy"]=c
c=copy.copy(E); c.support=(2.,np.inf); T["other support on a copy"]=c
class G(type(E)):
    __module__="users"
    def __getattribute__(s,n):
        if n in("Hf","sf"): return lambda x,r:object.__getattribute__(sp.Exponential,n)(x,r+.02)
        return super().__getattribute__(n)
T["__getattribute__"]=G("G")
class M(type):
    pass
class I(type(E)):
    __module__="users"
    def __init__(s,name):
        super().__init__(name); s.Hf=Call(lambda x,r:E.Hf(x,r+.02))
T["callable in __init__"]=I("I")
class S2(type(E)):
    __module__="users"; discrete=True
T["discrete flag"]=S2("S2")
class Cl(type(E)):
    __module__="users"; Hf=Call(lambda x,r:E.Hf(x,r+.02))
T["callable object in the class"]=Cl("Cl")
D=type("Dbl",(type(E),),{"__module__":"users","Hf":lambda s,x,r:E.Hf(x,r+.02),"hf":lambda s,x,r:E.hf(x,r+.02)})("Dbl")
T["Discretize of a changed one"]=sp.Discretize(D) if hasattr(sp,"Discretize") else None
C=type("Crow",(type(CrowAMSAA),),{"__module__":"users","cif":lambda s,x,a,b:CrowAMSAA.cif(x,2*a,b),"iif":lambda s,x,a,b:CrowAMSAA.iif(x,2*a,b),"log_iif":lambda s,x,a,b:CrowAMSAA.log_iif(x,2*a,b)})()
T["changed process"]=C; T["ChangePoint of a changed process"]=ChangePoint(C)
q=copy.copy(CrowAMSAA); 
for n in ("cif","iif","log_iif"): setattr(q,n,Call((lambda f:lambda x,a,b:f(x,2*a,b))(getattr(CrowAMSAA,n))))
T["callable objects on a copy of a process"]=q
for n in ("PH","AFT"): T[n+" of a changed one"]=getattr(sp,n)(D)
T["Frailty of a changed one"]=sp.Frailty(D)
for k,o in T.items():
    if o is None: continue
    r="is_own %s"%is_own(o)
    if isinstance(o,type(E)) :
        x=np.round(np.random.default_rng(1).exponential(12,40),2)
        try: m=o.fit(x); r+=" | %s %s %s"%(m.params,m.maximum,m.optimizer)+" maximum_exists %s check: %s"%(m.maximum_exists,str(m.maximum_check()).split("Answer")[1].split("\n")[0][:80])
        except Exception as e: r+=" | "+type(e).__name__+str(e)[:80]
    print("%-45s"%k,"<<< COUNTS AS OURS" if is_own(o) else "",r)
print("unchanged:",[(is_own(o),canonical_name(o)) for o in (sub("Life"),copy.copy(W),pickle.loads(pickle.dumps(W)),type("P",(type(W),),{"__module__":"users","note":3,"describe":lambda s:1})("My life"))])
x=np.round(np.random.default_rng(1).exponential(12,40),2); print("family's own fit",E.fit(x).params,"right for +.02:",E.fit(x).params-.02,"right for range .05:",.05)
