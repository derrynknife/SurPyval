import sys,re,numpy as np,warnings,surpyval as sp,scipy; sys.path.insert(0,sys.argv[1])
import surpyval.tests.univariate.test_silent_rows as t, inspect
src=inspect.getsource(t.test_additive_hazards_ask_every_row_for_a_hazard); src=src[src.index("def "):].replace("assert model.held_at","print('held',model.held_at,model.maximum,model.maximum_gap,repr(model.params),repr(float(model.neg_ll())),also if 'also' in dir() else ''); return #")
ns=dict(vars(t)); exec(src,ns); f=ns["test_additive_hazards_ask_every_row_for_a_hazard"]
print(np.__version__,scipy.__version__)
for m in t.test_additive_hazards_ask_every_row_for_a_hazard.pytestmark: 
    for a in m.args[1]:
        a=getattr(a,"values",a); a=a if isinstance(a,(tuple,list)) else (a,)
        try: f(*a)
        except Exception as e: print(type(e).__name__,e)
