"""The search that goes on to its end fails: what becomes of the answer that it began at?"""
import warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
from surpyval.multistate import parametric_panel as M; PP=M.ParametricPanelMultiState
t=[0,1.,2.,0,1.5,3.,0,2.,4.,0,1.,3.,0,2.,5.]; st=[0,1,2,0,0,1,0,1,1,0,1,2,0,0,2]; i=np.repeat(range(5),3)
o=PP._search.__func__
def run(alone,fail_at):
    n=[0]
    def s(cls,pdata,fitters,clock,start,mm,al=None,work=None,**k):
        n[0]+=1
        if work is None and fail_at: raise ValueError("made up: no such search")
        j=o(cls,pdata,fitters,clock,start,mm,al,work) if work is not None else o(cls,pdata,fitters,clock,start,mm,al)
        if work is not None: work.most=0          # (its work is spent)
        print("    a search ends at",round(j.neg_ll,6),j.maximum); return j
    PP._search=classmethod(s)
    try: m=PP.fit(t,st,i=i,transitions=[(0,1),(1,2)] if alone else [(0,1),(0,2),(1,2)],dist=sp.Weibull); print("  fit:",m.maximum,round(m.neg_ll(),6))
    except Exception as e: print("  fit:",type(e).__name__,e)
    PP._search=classmethod(o)
for al in(False,True):
    for f in(0,1): print("one way" if al else "three moves","further search","fails" if f else "works"); run(al,f)
