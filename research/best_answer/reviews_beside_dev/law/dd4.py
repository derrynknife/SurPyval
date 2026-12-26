import copy,warnings,time,numpy as np,autograd.numpy as anp,surpyval as sp
from surpyval.utils.aliases import canonical_name as cn
warnings.simplefilter("ignore")
bad=[(n,d.name,cn(d)) for n,d in vars(sp).items() if hasattr(d,"canonical_name") and isinstance(cn(d),str) and "changed" in cn(d)]; print("ours called changed:",bad)
t=time.time(); [cn(sp.Weibull) for _ in range(20000)]; print("time" , "ok" if time.time()-t<2 else "SLOW", )
r=np.random.default_rng([9620,1]); x=10*r.weibull(1.8,50); c=(r.random(50)<.2).astype(int); z=r.normal(size=(50,1)); g=np.arange(50)%8
def mk(way,base=sp.Weibull,f=.03):
    H=lambda x,*p:base.Hf(x,*p)+f*x; h=lambda x,*p:base.hf(x,*p)+f
    F=dict(Hf=H,hf=h,sf=lambda x,*p:anp.exp(-H(x,*p)),ff=lambda x,*p:-anp.expm1(-H(x,*p)),df=lambda x,*p:h(x,*p)*anp.exp(-H(x,*p)))
    if way=="later":
        o=copy.copy(base); [setattr(o,k,v) for k,v in F.items()]; return o
    return type("L",(type(base),),{k:(lambda v:lambda s,x,*p:v(x,*p))(v) for k,v in F.items()})("Mine")
J=lambda v:np.round(np.ravel(np.asarray(v,float)),6).tolist()
for way in ("later","class"):
    L=mk(way); T={}
    m=[None]
    def fit(): m[0]=L.fit(x,c=c); return m[0].params
    T["fit"]=fit
    T["cb"]=lambda:m[0].cb([5.,10.]); T["cb lr"]=lambda:m[0].cb([5.,10.],method="lr"); T["qf cb"]=lambda:m[0].cb([.1],on="qf"); T["param cb"]=lambda:m[0].param_cb("alpha"); T["mean"]=lambda:m[0].mean(); T["qf"]=lambda:m[0].qf([.1,.5]); T["MPP"]=lambda:L.fit(x,c=c,how="MPP").params; T["roles"]=lambda:[len(L.parameter_roles)]; T["lfp"]=lambda:L.fit(x,c=c,lfp=True).params
    for n in ("AFT","PH","PO","AH"): T[n]=lambda n=n:getattr(sp,n)(L).fit(x,Z=z,c=c).params
    T["frailty"]=lambda:sp.Frailty(L).fit(x,Z=z,c=c,groups=g).params
    T["Discretize"]=lambda:sp.Discretize(L).fit(np.ceil(x)).params; T["PromotionTime"]=lambda:sp.PromotionTime(L).fit(x,c=c).params; T["rba"]=lambda:L.fit(x).rba().params; T["pivotal"]=lambda:L.fit(x,how="MPP").cb([5.],method="pivotal")
    T["Distributional"]=lambda:sp.Distributional(L).fit(x,z,c=c).params
    T["G1"]=lambda:sp.recurrent.renewal.GeneralizedRenewal.fit(np.cumsum(x),i=np.ones(50),dist=L).params if hasattr(sp.recurrent.renewal,"GeneralizedRenewal") else "none"
    T["repr"]=lambda:(_ for _ in ()).throw(ValueError(repr(m[0]).split("\n")[2]))
    for n,f in T.items():
        try: print(way,n,J(f()))
        except Exception as e: print(way,n,type(e).__name__,str(e)[:150])
