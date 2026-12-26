import warnings,time,numpy as np; warnings.simplefilter("ignore")
from surpyval import CrowAMSAA
from surpyval.recurrent import CoxLewis
for d in (CrowAMSAA,CoxLewis):
  for fr in ("gamma","lognormal","inverse_gaussian","positive_stable"):
    for x in ([14.,14,9],):
        try: m=d.fit(x,[1,2,3],[0,0,1],frailty=fr); print(d.name,fr,m.maximum,m.params,m.theta)
        except Exception as e: print(d.name,fr,"REF",str(e)[:110])
