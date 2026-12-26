from shift import *
import copy,pickle
out=print
g=F['Exponential'][0]
out("== pickle, copy, dict")
D=shifted("Exponential",g,cname="PickMe"); m=D.fit(X)
for n,f in (("copy",lambda:copy.copy(D)),("deepcopy",lambda:copy.deepcopy(D)),("deepcopy model",lambda:copy.deepcopy(m).dist)):
    try: k=f(); out(n,k.fit(X).params,k.fit(X).maximum)
    except Exception as e: out(n,"!",str(e)[:120])
try: q=type(m).from_dict(json.loads(json.dumps(m.to_dict()))); out("dict round trip",q.params,"sf",q.sf(5.),"was",m.sf(5.))
except Exception as e: out("to_dict !",str(e)[:220])

import sys; mod=type(sys)("users"); sys.modules["users"]=mod; mod.PickMe=type(D)
q=pickle.loads(pickle.dumps(D)); out("pickle",q.fit(X).params,q.fit(X).maximum); q=pickle.loads(pickle.dumps(m)); out("pickle model",q.params,q.sf(5.),q.maximum)
