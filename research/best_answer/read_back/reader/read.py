import sys,json,warnings; sys.path.insert(0,"../wt/rb"); from make import *; o=json.load(open(sys.argv[1])); res=[]
for l,d,how,fx,wd,q,s in o:
    if q is None: res.append(None); continue
    try: m=sp.from_dict(q); res.append([says(m),json.loads(json.dumps(m.to_dict(with_data=wd)))])
    except Exception as e: res.append(["ERR "+type(e).__name__+str(e)[:200],None])
json.dump(res,open(sys.argv[2],"w")); print(sys.argv[1:],len(res),"errors",[r[0] for r in res if r and r[1] is None][:4])
