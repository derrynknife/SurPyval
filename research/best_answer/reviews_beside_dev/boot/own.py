import numpy as np,copy,warnings,autograd.numpy as anp,surpyval as sp; warnings.simplefilter("ignore")
from surpyval.univariate.parametric import _bootstrap as B
r=np.random.default_rng([9830,1]); x=10*r.weibull(1.6,25); W=sp.Weibull
class Same(type(W)): pass
F=dict(Hf=lambda s,x,a,b:(x/a)**b+.03*x,hf=lambda s,x,a,b:b/a*(x/a)**(b-1)+.03)
F.update(sf=lambda s,x,*p:anp.exp(-s.Hf(x,*p)),ff=lambda s,x,*p:-anp.expm1(-s.Hf(x,*p)),df=lambda s,x,*p:s.hf(x,*p)*s.sf(x,*p),log_sf=lambda s,x,*p:-s.Hf(x,*p),log_ff=lambda s,x,*p:anp.log(s.ff(x,*p)),log_df=lambda s,x,*p:anp.log(s.hf(x,*p))-s.Hf(x,*p),log_hf=lambda s,x,*p:anp.log(s.hf(x,*p)))
Mine=type("Mine",(type(W),),F); later=copy.copy(W); [setattr(later,k,v.__get__(later)) for k,v in F.items()]
cap=copy.copy(W); cap.bounds=((0,9.),(0,None))
for nm,D in (("ours",W),("same law, own class",Same("Mine")),("changed class",Mine("Mine")),("changed copy, called Weibull",later),("narrower range",cap)):
    try:
        m=D.fit(x); rows=B._rows(m); one=B._solved_together(m,rows,None) is not None; b=m.bootstrap(15,random_state=1); f=b.models[2]
        q=np.repeat(x,1); 
        print(nm,m.optimizer,"together:",one,np.round(m.params,4),"refit 3",np.round(b.params[2],4),"its likelihood by its own functions",round(float(f.neg_ll()),5),type(f.dist).__name__)
    except Exception as e: print(nm,type(e).__name__,str(e)[:200])
for nm,kw in (("fixed",dict(fixed={"beta":1.5})),("lfp",dict(lfp=True)),("zi",dict(zi=True)),("offset",dict(offset=True)),("tr",dict(tr=np.full(25,60.))),("w",dict(w=np.linspace(.5,1.5,25)))):
    m=W.fit(np.r_[0,x] if nm=="zi" else x,**kw); print(nm,m.optimizer,B._solved_together(m,B._rows(m),None) is not None)
m=W.fit(x); m2=sp.from_dict(m.to_dict()); 
try: print("restored",m2.bootstrap(5,random_state=1).params[0])
except Exception as e: print("restored",str(e)[:100])
