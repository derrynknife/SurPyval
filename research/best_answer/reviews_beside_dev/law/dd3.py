exec(open("dd.py").read().split("# 1. a law")[0].replace("from surpyval.utils.aliases import is_own\n","is_own=getattr(A,'is_own',lambda d:None)\n"))
# laws whose change is of the support, the parameters, or that count lives; and what is saved
z=r.normal(size=60); x=5+8*r.weibull(1.8,60)*np.exp(-.3*z)
class Shift(type(W)):
    "support from 5"
    def __init__(s,n): super().__init__(n); s.support=(5.,np.inf)
    def Hf(s,x,a,b): return ((x-5)/a)**b
    def hf(s,x,a,b): return b/a*((x-5)/a)**(b-1)
    def sf(s,x,*p): return anp.exp(-s.Hf(x,*p))
    def ff(s,x,*p): return -anp.expm1(-s.Hf(x,*p))
    def df(s,x,*p): return s.hf(x,*p)*s.sf(x,*p)
    def log_sf(s,x,*p): return -s.Hf(x,*p)
    def log_df(s,x,*p): return anp.log(s.hf(x,*p))-s.Hf(x,*p)
    def log_ff(s,x,*p): return anp.log(s.ff(x,*p))
class Three(type(W)):
    "a third parameter, a constant hazard"
    def __init__(s,n):
        super().__init__(n); s.k=3; s.bounds=((0,None),(0,None),(0,None)); s.parameter_names=["alpha","beta","rate"]; s.param_map={"alpha":0,"beta":1,"rate":2}
    def Hf(s,x,a,b,g): return (x/a)**b+g*x
    def hf(s,x,a,b,g): return b/a*(x/a)**(b-1)+g
    sf=Shift.sf; ff=Shift.ff; df=Shift.df; log_sf=Shift.log_sf; log_df=Shift.log_df; log_ff=Shift.log_ff
    def _parameter_initialiser(s,d,*a,**k): return np.array([10.,1.5,.01])
class Rate(type(W)):
    "the first parameter is a rate under the name of the scale"
    def Hf(s,x,a,b): return (x*a)**b
    def hf(s,x,a,b): return b*a*(x*a)**(b-1)
    sf=Shift.sf; ff=Shift.ff; df=Shift.df; log_sf=Shift.log_sf; log_df=Shift.log_df; log_ff=Shift.log_ff
for cl in (Shift,Three,Rate):
    try: L=cl("Mine")
    except Exception as e: print(cl.__name__,"cannot be made",e); continue
    show(cl.__name__,lambda:sp.Distributional(L).fit(x,z[:,None]))
    show(cl.__name__+" MixtureCure",lambda:sp.MixtureCure(L).fit(x,z[:,None]))
cap=(lambda x,a,b:(x/a)**b+.03*x, lambda x,a,b:b/a*(x/a)**(b-1)+.03)
for called,way in (("Weibull","later"),("Mine","class")):
    m=sp.Distributional(changed(W,*cap,called,way)).fit(x,z[:,None])
    try: d=m.to_dict(); q=sp.from_dict(d); print(called,way,"saved as",d["distribution"],"sf(10)",m.sf(10.,np.zeros((1,1))),"restored",q.sf(10.,np.zeros((1,1))))
    except Exception as e: print(called,way,"save:",type(e).__name__,str(e)[:200])
    try: m=changed(W,*cap,called,way).fit(x); d=m.to_dict(); q=sp.from_dict(d); print("  plain fit saved, sf",m.sf(10.),q.sf(10.))
    except Exception as e: print("  plain save:",type(e).__name__,str(e)[:160])
print(repr(sp.Distributional(changed(sp.Gauss,sp.Normal.Hf,sp.Normal.hf,"Gauss","later"))))
class G(type(sp.Weibull)): pass
for n in ("Galton","weibull","Normal","Gamma"):
    g=G(n) ; print(n,g.name,A.canonical_name(g),is_own(g)); 
    for b in (sp.MixtureCure,sp.PromotionTimeCure,sp.ZeroInflated): 
        try: print("   ",repr(b(g))[:70],"latency",b(g).dist.latency.name, type(b(g).dist.latency) is type(sp.Weibull))
        except Exception as e: print("   ",type(e).__name__,str(e)[:110])
