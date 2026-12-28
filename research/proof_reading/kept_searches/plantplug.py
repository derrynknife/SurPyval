"""Plants a fault in one spelling only ("profile") of a likelihood-ratio bound.
PLANT: none | scale (another likelihood) | rows (the likelihood of other data)
| plan (another cost) | edge (another scale on an edge) | state (the likelihood
reads a state of the module's). LOG: file for the tests in which it took hold."""
import os, functools
FLAG=[None]; HELD=[0]; BUILT={}
PLANT=os.environ.get("PLANT","none"); LOG=os.environ["LOG"]
def on(): return FLAG[0]=="profile"
def state(f):
    @functools.wraps(f)
    def g(*a,**k):
        r=f(*a,**k); return r*1.05 if on() else r
    g.__dict__.pop("__wrapped__",None); return g
def scaled(f): 
    def g(*a,**k): return f(*a,**k)*1.05
    return g
def pytest_collection_finish(session):
    import surpyval.tests.conformance.test_options as o
    from surpyval.univariate.regression._likelihood_ratio import LikelihoodRegion as R
    old=o._outcome
    def outcome(call,how):
        FLAG[0]=how
        try: return old(call,how)
        finally: FLAG[0]=None
    o._outcome=outcome
    init=R.__init__
    def new(self,neg_ll,*a,**k):
        BUILT[FLAG[0]]=BUILT.get(FLAG[0],0)+1
        a=list(a); hit=False
        if PLANT=="scale" and on(): neg_ll=scaled(neg_ll); hit=True
        if PLANT=="state": hit=on(); neg_ll=state(neg_ll)
        if hit or PLANT=="state":
            w=state if PLANT=="state" else scaled
            if len(a)>6 and a[6] is not None: a[6]=w(a[6])
            elif k.get("neg_ll_grad") is not None: k["neg_ll_grad"]=w(k["neg_ll_grad"])
        HELD[0]+=hit; init(self,neg_ll,*a,**k)
        if PLANT=="edge" and on(): self._lr_edge_scale=lambda *q:1e-9; HELD[0]+=1
    R.__init__=new
    if PLANT=="rows":
        import surpyval.multistate._interval as I, surpyval.multistate._forward as F, surpyval.univariate.competing_risks.regression._interval_likelihood as C
        def after(cls,name):
            i=cls.__init__
            def n(self,*a,**k):
                i(self,*a,**k)
                if on(): setattr(self,name,getattr(self,name)*1.05); HELD[0]+=1
            cls.__init__=n
        after(I.IntervalLikelihood,"n")
    if PLANT=="plan":
        from surpyval.recurrent.parametric.release_time import _Plan as Q
        i=Q.__init__
        def n(self,*a,**k):
            i(self,*a,**k)
            if on():
                for m,v in list(vars(self).items()):
                    if isinstance(v,float): setattr(self,m,v*1.05); HELD[0]+=1
        Q.__init__=n
def pytest_runtest_setup(item): HELD[0]=0; BUILT.clear()
def pytest_runtest_teardown(item):
    with open(LOG,"a") as f: f.write(f"{item.nodeid}\t{HELD[0]}\t{dict(BUILT)}\n")
