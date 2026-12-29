import os,json
def pytest_collection_finish(session):
    import surpyval.tests.conformance.test_options as o
    from dataclasses import replace
    old=o._outcome; sp=o.spelling_problems
    OTHER={"sf":"ff","ff":"sf","Hf":"sf","hf":"df","df":"hf","cif":"iif","mcf":"iif"}
    def outcome(call,how):
        p=getattr(call,"__self__",None)
        if not isinstance(p,o._Probe): return old(call,how)
        f=p.fname; s0=p.spec
        if how=="Profile" and p.base.on and len(p.base.on)>1: p.fname=p.base.on[1]
        if how=="Bootstrap": p.spec=lambda h: (lambda s: replace(s,kwargs={**s.kwargs,**({"random_state":s.kwargs["random_state"]+1} if "random_state" in s.kwargs else {})}))(s0(h))
        try: return old(call,how)
        finally:
            p.fname=f; p.__dict__.pop("spec",None)
    o._outcome=outcome
    def problems(call,kinds,**k):
        out=sp(call,kinds,**k); p=getattr(call,"__self__",None)
        if isinstance(p,o._Probe):
            g=p.swept()|set(o.also_offered(p.case,p.name)); open(os.environ["LOG"],"a").write(json.dumps([p.case.name,p.name,"on" if p.base.on and len(p.base.on)>1 and "lr" in g else "",any("'Profile'" in q for q in out),"boot" if "bootstrap" in g else "",any("'Bootstrap'" in q for q in out)])+"\n")
        return out
    o.spelling_problems=problems
