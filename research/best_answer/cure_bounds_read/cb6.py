import sys; src=open("../cb1.py").read(); sys.argv=["",".","0","1","0"]; exec(src.split("s=part")[0]); import textwrap
from surpyval._likelihood_ratio import precision as PR, engine as EN
body=textwrap.dedent(src.split("while time.time()<end:\n")[1].split("    m,w=quiet")[0]); s=36; exec(body); m,w=quiet(lambda:sp.PromotionTimeCure(getattr(sp,lat)).fit(x,**kw))
g=PR.is_far
def spy(a,b):
    v=g(a,b)
    if v: print("FAR at",np.array(a),"of",np.array(b))
    return v
PR.is_far=spy
S=lr_search=None
from surpyval.univariate.regression._likelihood_ratio import lr_search
cls=type(lr_search(m,reported=True)); o=cls._profile_neg_ll
def pr(self,idx,value,*a,**k):
    v=o(self,idx,value,*a,**k); path=k.get("path") or next((q for q in a if hasattr(q,"u")),None)
    last=None
    if path is not None and len(path.w):
        co=self._lr_coords()[0]; fr=[j for j in range(len(co)) if j!=idx]; last=[co[j].from_u(z) for j,z in zip(fr,path.u[int(np.argmin(np.abs(np.asarray(path.w)-co[idx].to_u(value))))])]
    print("  at %.8g deviance %.7f others"%(value,2*(float(v)-float(m.neg_ll()))),last)
    return v
cls._profile_neg_ll=pr
print(quiet(lambda:m.param_cb("theta_coef_1",alpha_ci=.01,bound="upper",method="lr"))[0])
