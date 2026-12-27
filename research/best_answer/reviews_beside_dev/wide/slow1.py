import sys,time,signal,warnings,numpy as np,surpyval as sp,io,contextlib
with contextlib.redirect_stdout(io.StringIO()): from ind import data
warnings.simplefilter("ignore")
class L(BaseException): pass
def h(*a): raise L
signal.signal(signal.SIGALRM,h)
def T(nm,f):
    t=time.time(); signal.alarm(80)
    try: m=f(); o=(round(-float(m.neg_ll()),3),m.maximum)
    except L: o="over 80"
    except Exception as e: o=type(e).__name__
    signal.alarm(0); print("  ",nm,round(time.time()-t,1),o,flush=True)
x,c,tl,tr,Z=data("Beta",0,"running+found","both some"); T("Beta lfp",lambda:sp.Beta.fit(x,c=c,tl=tl,tr=tr,lfp=True)); T("Beta PH",lambda:sp.PH(sp.Beta).fit(x,Z=Z[:,None],c=c,tl=tl,tr=tr))
