# default plotting positions, for two trees: writes results; compared by pd2. seeds first
import warnings,sys,json,pickle; warnings.simplefilter("ignore")
import matplotlib; matplotlib.use("Agg")
import numpy as np,surpyval as sp
O={}
def put(k,f):
    try: v=f(); O[k]=np.asarray(v,float).tolist() if not isinstance(v,str) else v
    except Exception as e: O[k]=type(e).__name__+": "+str(e)[:150]
F=["Weibull","Gumbel","GumbelLEV","Normal","LogNormal","Logistic","LogLogistic","Exponential","Rayleigh","Gompertz","ExpoWeibull","Gamma","Beta","GeneralizedGamma","GeneralizedF","InverseGaussian","BirnbaumSaunders","Uniform","Hypoexponential","Beta4","Frechet","Pareto","Lomax","HalfNormal","NegativeBinomial"]
F=[f for f in F if hasattr(sp,f)]
for s in range(14):
    r=np.random.default_rng([117,s]); n=25; x=np.round(r.weibull(1.7,n)*(4 if s%2 else 400)+1); 
    if s in(2,3): x=x+r.random(n)
    d={"c":(r.random(n)<.3).astype(int)}
    if s==4: d["n"]=r.integers(1,5,n)
    if s==5: d["tl"]=x*.4
    if s==6: d["c"]=r.choice([-1,0,1],n)
    if s==7: d["w"]=r.uniform(.3,2,n)
    if s==8: d.update(offset=True)
    if s==9: d.update(lfp=True); d["c"]=np.where(x>np.median(x),1,0)
    if s==10: d.update(zi=True); x=np.r_[0,0,0,x[3:]]; d["c"][:3]=0
    if s==11: d["tr"]=np.full(n,x.max()+2)
    for f in F:
        X=x/(x.max()+5) if f.startswith("Beta") else x; D=dict(d)
        if f.startswith("Beta"): 
            for k in("tl","tr"):
                if k in D: D[k]=D[k]/(x.max()+5)
        dist=getattr(sp,f)
        for how in("MLE","MPS","MSE","MOM"): 
            if s<12 or how=="MLE": put((s,f,how,""),lambda:np.r_[dist.fit(X,how=how,**D).params])
        for h in(None,"Nelson-Aalen","Fleming-Harrington","Median","Kaplan-Meier"):
            put((s,f,"MPP",h),lambda:dist.fit(X,how="MPP",**D,**({"heuristic":h} if h else {})).params)
        put((s,f,"start",""),lambda:dist._parameter_initialiser(sp.SurpyvalData(X,d["c"] if s!=6 else np.abs(d["c"]))))
for h in("Nelson-Aalen","nelson-aalen","Fleming-Harrington","fleming-harrington","Median"):
    put(("mle with",h),lambda:sp.Weibull.fit(x,how="MLE",heuristic=h).params)
x=np.round(np.random.default_rng(5).weibull(1.7,20)*4+1)
if sys.argv[2]=="base":
    save={}
    for f in("Weibull","LogNormal","Gumbel"): save[f]=getattr(sp,f).fit(x,how="MPP").to_dict(with_data=True); a=dict(save[f]); a.pop("mpp_options",None); save[f+" old"]=json.loads(json.dumps(a)); save[f]=json.loads(json.dumps(save[f]))
    json.dump(save,open("../pd_saved.json","w"))
for k,v in json.load(open("../pd_saved.json")).items():
    m=sp.from_dict(v)
    put(("saved",k,"pivotal"),lambda:m.quantile_cb([.1,.5],method="pivotal",random_state=3)); put(("saved",k,"bootstrap"),lambda:m.quantile_cb([.1,.5],method="bootstrap",n_boot=60,random_state=3))
    put(("saved",k,"bca"),lambda:m.quantile_cb([.1],method="bca",n_boot=60,random_state=3))
    put(("saved",k,"plot"),lambda:[len(m.plot().lines)])
put("mix plot",lambda:np.r_[sp.MixtureModel.fit(x=np.r_[x,x*9],dist=sp.Weibull,m=2).get_plot_data()["F"]]); put("fit_best MPP",lambda:str(sp.fit_best(x,how="MPP").dist.name) if hasattr(sp,"fit_best") else "")
pickle.dump(O,open(sys.argv[1],"wb"))
