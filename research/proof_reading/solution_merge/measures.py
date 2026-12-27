"""model.solution of fits by every measure, before and after saving: what is
said of the number of answers, and by which theorem."""
import warnings,io,json; import numpy as np, surpyval as sp; warnings.simplefilter("ignore")
r=np.random.default_rng(3); n=24; Z=np.tile([0.,1.],12); x=np.round(10*r.weibull(2,n)*np.exp(.3*Z),2); tl=np.where(np.arange(n)%3==0,.3*x,0)
def say(tag,f):
    try: m=f()
    except Exception as e: print(f"{tag:44s} no fit: {type(e).__name__} {str(e)[:90]}"); return
    out=[]
    for k,mm in (("fit",lambda:m),("saved",lambda:sp.from_dict(json.loads(json.dumps(m.to_dict())))),("saved with data",lambda:sp.from_dict(json.loads(json.dumps(m.to_dict(with_data=True)))))):
        try: q=mm(); s=q.solution; c=s.count_optima(); out.append((k,s.measure,s.status,s.n_optima,c.how,c.theorem or c.why[:50]))
        except Exception as e: out.append((k,type(e).__name__,str(e)[:110]))
    print(f"{tag:44s}",*(out if len({o[1:] for o in out})>1 else out[:1]),sep="\n      ")
for d in ("Weibull","Normal","Gumbel","LogNormal","Exponential","Gamma"):
    for how in ("MLE","MPS","MSE","MPP","MOM"):
        for nm,kw in (("",{}),(" late",{"tl":tl}),(" shut",{"tr":40.})):
            say(f"{d} {how}{nm}",lambda:getattr(sp,d).fit(x,how=how,**kw))
for f in (sp.WeibullPH,sp.LogNormalAFT,sp.WeibullAFT,sp.PO(sp.LogLogistic),sp.ExponentialPH,sp.AL(sp.Normal,sp.life_models.Linear) if hasattr(sp,"AL") else sp.NormalAFT if hasattr(sp,"NormalAFT") else sp.GumbelPH if hasattr(sp,"GumbelPH") else sp.WeibullPH):
    for how in ("MLE","MPS","MOM","MSE"):
        for nm,kw in (("",{}),(" late",{"tl":tl})):
            say(f"{f._repr_name()} {how}{nm}",lambda:f.fit(x,Z,how=how,**kw))
