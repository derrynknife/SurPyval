import sys,time,warnings,json,numpy as np,surpyval as sp
warnings.simplefilter('ignore')
from surpyval.tests.conformance import registry as R
from surpyval.tests._helpers import fresh_conformance_fit as FF
out={}; T=time.time(); p=int(sys.argv[1])
for i,(n,c) in enumerate(R.CASE_BY_NAME.items()):
    if i%2!=p: continue
    if time.time()-T>230: out['STOP']=i; break
    try:
        a=time.time(); m=FF(n); f=time.time()-a
    except Exception as e: out[n]='fit '+type(e).__name__+str(e)[:60]; continue
    if not hasattr(m,'to_dict'): continue
    try:
        t=time.time(); d=m.to_dict(); t=time.time()-t
        def lab(o,path=''):
            r={}
            if isinstance(o,dict):
                for k,v in o.items():
                    if k in('maximum','maximum_gap','maximum_exists') and not isinstance(v,(dict,list)): r[path+k]=(v if k!='maximum_gap' else 'gap')
                    else: r.update(lab(v,path+str(k)+'.'))
            elif isinstance(o,list) and len(o)<50:
                for j,v in enumerate(o): r.update(lab(v,path+str(j)+'.'))
            return r
        d2=json.loads(json.dumps(d,default=float)); out[n]=[getattr(m,'maximum',None) if isinstance(getattr(m,'maximum',None),(str,type(None))) else 'obj',lab(d2),round(t,4)]
    except Exception as e: out[n]='dict '+type(e).__name__+str(e)[:80]
json.dump(out,open(sys.argv[2],'w'))
