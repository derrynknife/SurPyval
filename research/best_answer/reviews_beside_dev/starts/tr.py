"""pytest plugin: where a direct solution is found inside a fit of something else than one sample. Writes the package's frames."""
import sys,os,collections,atexit
from surpyval.univariate.parametric.fitters import direct_shape as d, mle as m
C=collections.Counter(); o=d._solved; R=os.path.dirname(sys.modules["surpyval"].__file__)
SEEN={}
def f(*a,**k):
    s=o(*a,**k)
    leak=d._BY_A_SEARCH.get()
    fr=sys._getframe(1); L=[]; test=""
    while fr:
        n=fr.f_code.co_filename
        if n.startswith(R):
            r=n[len(R)+1:]
            if r.startswith("tests/"): test=test or r+":"+fr.f_code.co_name
            elif not r.startswith(("univariate/parametric/fitters/direct_shape","univariate/parametric/fitters/mle","univariate/parametric/optimised_fit","utils/")): L.append(r+":"+fr.f_code.co_name)
        fr=fr.f_back
    if L:
        key=("SEARCHED" if leak else "DIRECT" if s is not None else "none",tuple(L[:3])); C[key]+=1; SEEN.setdefault(key,test)
    return s
d._solved=f
for mod in (m,):
    for k,v in list(vars(mod).items()):
        if v is o: setattr(mod,k,f)
def out():
    with open(os.environ["TROUT"]+f".{os.getpid()}","w") as h:
        for (w,L),n in C.most_common(): h.write(f"{w}\t{n}\t{' < '.join(L)}\t{SEEN[(w,L)]}\n")
atexit.register(out)
def pytest_sessionfinish(session): out()
