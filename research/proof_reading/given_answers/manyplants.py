"""Another fault in each spelling of a kind, in one run. LOG gets, for each unit, which spellings of the kinds it gives bounds for were found."""
import os,json
SAY={"likelihood":"level","likelihood-ratio":"refits/one side","profile":"wald","Profile":"scale","BOOTSTRAP":"level","Bootstrap":"wald","BCA":"level","BCa":"bootstrap","WALD":"level","EXACT":"level"}
FLAG=[None]; HELD=[0]; NOW=[None]
def pytest_collection_finish(session):
    import surpyval.tests.conformance.test_options as o
    from surpyval.univariate.regression._likelihood_ratio import LikelihoodRegion as R
    old=o._outcome; sp=o.spelling_problems
    def outcome(call,how):
        if NOW[0] is None: return old(call,how)
        p=getattr(call,"__self__",None); FLAG[0]=how
        try:
            if not isinstance(p,o._Probe): return old(call,how)
            fault=SAY.get(how); a,s=p.alpha,p.side
            if fault=="level": p.alpha=a*1.01
            if how=="likelihood-ratio" and p.base.sides: p.side="upper"
            go=call
            if fault in("wald","bootstrap"): go=lambda h: call(fault)
            try: return old(go,how)
            finally: p.alpha,p.side=a,s
        finally: FLAG[0]=None
    o._outcome=outcome
    def problems(call,kinds,**k):
        p=getattr(call,"__self__",None); on=isinstance(p,o._Probe)
        if not on: return sp(call,kinds,**k)
        NOW[0]=1; HELD[0]=0
        try: out=sp(call,kinds,**k)
        finally: NOW[0]=None
        given=p.swept()|set(o.also_offered(p.case,p.name)); state={}
        for kind in o.BOUND_METHOD_SPELLINGS:
            if kind not in given: continue
            got=old(p.call,kind)
            for w in o.BOUND_METHOD_SPELLINGS[kind]:
                if w in SAY: state[w]=[any(f"method={w!r}" in q for q in out),got[0]+(str(got[2])[:90] if got[0]=="refused" else str(got[1].ravel()[:2].tolist()))]
        with open(os.environ["LOG"],"a") as f: f.write(json.dumps([p.case.name,p.name,p.case.model_class,HELD[0],bool(p.base.sides),state])+"\n")
        return out
    o.spelling_problems=problems
    init=R.__init__
    def new(self,neg_ll,*a,**k):
        if FLAG[0]=="Profile":
            HELD[0]+=1; f=neg_ll; neg_ll=lambda *x,**y:f(*x,**y)*1.05
        init(self,neg_ll,*a,**k)
    R.__init__=new
