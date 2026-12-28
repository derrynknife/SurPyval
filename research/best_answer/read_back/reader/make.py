"""Many fits, saved: what each says, fresh. OUT"""
import sys,json,warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore"); np.seterr(all="ignore")
r=np.random.default_rng(6); X=np.round(r.weibull(2,14)*10,2)+.3; C=(r.random(14)<.3).astype(int); I=np.c_[X,X+1]; out=[]
D={"x":dict(x=X),"cens":dict(x=X,c=C),"n":dict(x=X,c=C,n=r.integers(1,5,14)),"w":dict(x=X,c=C,w=r.uniform(.5,2,14)),"int":dict(x=I,c=np.full(14,2)),"tl":dict(x=X,c=C,tl=X*.5),"tl1":dict(x=X,tl=np.full(14,.1)),"tr":dict(x=X,tr=np.full(14,60.)),"trs":dict(x=X,tr=X*1.6),"off":dict(x=X,c=C,offset=True),"lfp":dict(x=X,c=C,lfp=True),"zi":dict(x=np.r_[X,0,0],zi=True),"init":dict(x=X,c=C,init=[9.,2.]),"left":dict(x=X,c=np.where(C==1,-1,0)),"two":dict(x=[3.,3,5,5]),"line":dict(x=[4.,4,4,9],c=[0,0,0,1])}
L=["Weibull","Exponential","Normal","LogNormal","Gumbel","GumbelLEV","Logistic","LogLogistic","Gamma","Gompertz","Rayleigh","ExpoWeibull","Beta","BirnbaumSaunders","InverseGaussian","GeneralizedGamma","Uniform","Geometric","Poisson","Binomial","NegativeBinomial","DiscreteWeibull"]
def says(m):
    o={}
    for k,f in dict(check=lambda:[getattr(m.maximum_check(),a) for a in("status","theorem","exists_theorem","why")],gap=lambda:m.maximum_check().gap,exists=lambda:m.maximum_exists,sol=lambda:str(m.solution),max=lambda:m.maximum,aic=lambda:float(m.aic()),repr=lambda:repr(m),cb=lambda:np.ravel(m.cb([5.,8.])).tolist(),sf=lambda:np.ravel(m.sf([5.,8.])).tolist(),pcb=lambda:np.ravel(m.param_cb(m.dist.parameter_names[0])).tolist()).items():
        try: o[k]=f()
        except Exception as e: o[k]="ERR "+type(e).__name__+": "+str(e)[:120]
    return json.loads(json.dumps(o,default=str))
if __name__=="__main__":
    for l in L:
        F=getattr(sp,l,None)
        if F is None: continue
        for d,k in D.items():
            for how in ("MLE","MPS","MSE","MOM","MPP"):
                for fx in (None,0,1):
                    if fx is not None and (d not in("x","cens","tl","off") or how=="MPP"): continue
                    kk=dict(k); 
                    if l in("Geometric","Poisson","Binomial","NegativeBinomial","DiscreteWeibull"):
                        if d not in("x","cens","n"): continue
                        kk["x"]=np.round(kk["x"])+1
                    if l=="Beta": kk["x"]=np.asarray(kk["x"])/40; kk={a:(np.asarray(b)/40 if a in("tl","tr") else b) for a,b in kk.items()}
                    if fx is not None:
                        try: p=F.fit(kk["x"]); kk["fixed"]={F.parameter_names[fx]:float(np.atleast_1d(p.params)[fx])}
                        except Exception: continue
                    try: m=F.fit(how=how,**kk)
                    except Exception as e: continue
                    if not hasattr(m,"to_dict"): continue
                    for wd in (True,False):
                        try: out.append([l,d,how,fx,wd,json.loads(json.dumps(m.to_dict(with_data=wd))),says(m) if wd else None])
                        except Exception as e: out.append([l,d,how,fx,wd,None,"ERR "+type(e).__name__+str(e)[:100]])
    json.dump(out,open(sys.argv[1],"w")); print(len(out),"saved",sum(o[5] is None for o in out),"not savable",set(o[6] for o in out if o[5] is None))
