import sys,time,pickle
from common import *
from surpyval.recurrent import InflectionS,ChangePoint,GoelOkumoto,CoxLewis,LloydLipow
from surpyval.utils.no_maximum import NoFiniteMaximumError
rng=np.random.default_rng(909); out=[]
S=[draw(rng,str(k)) for k in rng.choice(["one","counts","mixed"],45)]
for k,s in enumerate(S):
    for how in ("MLE","MSE"):
        t=time.perf_counter()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try: m=InflectionS.fit(**s.args(),how=how); p=m.params; st=m.maximum
            except Exception as e: p=None; st=type(e).__name__+" "+str(e)[:60]
        out.append((k,how,p,st,sorted({str(z.message)[:45] for z in w}),time.perf_counter()-t))
for k,s in enumerate(S[:45]):
    q=s.sys[0]
    if len(s.sys)>1 or len(q["x"])<8: continue
    for B in (GoelOkumoto,CoxLewis):
        t=time.perf_counter()
        try: m=ChangePoint(B).fit(q["x"]); p=np.r_[m.params,m.change_point["tau"],-m.neg_ll()]; st=m.maximum
        except Exception as e: p=None; st=type(e).__name__
        out.append((k,"CP"+type(B).__name__,p,st,[],time.perf_counter()-t))
pickle.dump((S,out),open(sys.argv[1],"wb"))
