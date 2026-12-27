import sys; sys.path.insert(0,".")
import numpy as np, surpyval as sp
inf=np.inf
# every censored row carries its window; whole data, or one whole group, censored
g=np.random.default_rng(4); n=40; z=np.repeat([0.,1.],20)
life=np.where(z==0,8,11)*g.weibull(2.,n)+1
def data(side,where):
    cen=np.ones(n,bool) if where=="all rows" else z==1
    lo=np.round(life*g.uniform(.3,.9,n),1); hi=np.round(life*g.uniform(1.1,2.,n),1); x=np.round(life,1)
    far=g.uniform(0,1,n)<.4       # some windows start / end further off, so the shape is told
    if side=="L":
        tl=np.where(cen,lo,-inf); A=dict(x=np.where(cen,hi,x),c=np.where(cen,-1,0),tl=tl); iv=np.column_stack([np.where(cen,lo,x),np.where(cen,hi,x)])
        w=("tl",tl)
    else:
        tr=np.where(cen,hi,inf); A=dict(x=np.where(cen,lo,x),c=np.where(cen,1,0),tr=tr); iv=np.column_stack([np.where(cen,lo,x),np.where(cen,hi,x)]); w=("tr",tr)
    return A,{"x":iv,"c":np.where(cen,2,0),w[0]:w[1]}
def run(f,d):
    try: m=f(d); return ("fits",float(m.neg_ll()) if hasattr(m,"neg_ll") else float(m.log_likelihood),str(getattr(m,"maximum",""))[:30])
    except Exception as e: return ("refuses",type(e).__name__+": "+str(e)[:230])
for where in("one group","all rows"):
    for side in("L","R"):
        A,B=data(side,where)
        fs={d:(lambda q,d=d:getattr(sp,d).fit(**q)) for d in("Weibull","Exponential","LogNormal","Gamma")}
        fs["Weibull lfp"]=lambda q:sp.Weibull.fit(**q,lfp=True)
        for r in("WeibullPH","ExponentialPH","LogNormalAFT","WeibullPO","WeibullDistributional","WeibullMixtureCure","CoxPH","RoystonParmarPH"):
            fs[r]=lambda q,r=r:getattr(sp,r).fit(q["x"],Z=z[:,None],**{k:v for k,v in q.items() if k!="x"})
        for k,f in fs.items():
            a,b=run(f,A),run(f,B)
            ok=a[0]==b[0] and (abs(a[1]-b[1])<1e-4 if a[0]=="fits" else a[1]==b[1])
            print("same   " if ok else "DIFFERS",where,side,k,a if ok else (a,b),flush=True)
