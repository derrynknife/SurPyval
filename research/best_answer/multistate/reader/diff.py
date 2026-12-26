"""What the last head refuses and the one before it fitted."""
import json,glob
def rd(p): 
    o={}
    for f in glob.glob(p):
        for l in open(f):
            if l.startswith("{"): d=json.loads(l); o[d["name"],d["seed"]]=d
    return o
a,b,d=rd("old/r.*.ms.*"),rd("r.*.ms.*"),rd("r.*.dev.*")
for k in sorted(b):
    x,y=a.get(k),b[k]
    if x and y["max"].startswith("RAISES") and not x["max"].startswith("RAISES"): print(k,"| dev",d.get(k,{}).get("max"),"| before",x["max"],x.get("ex"),x.get("th","")[-10:],[round(v,3) for v in x.get("p",[])],"| now",y["max"][7:],y["msg"][:110])
    if x and x["max"].startswith("RAISES") and not y["max"].startswith("RAISES"): print("FITTED AGAIN",k,x["max"],y["max"],y.get("p"))
    if x and "nll" in x and "nll" in y and abs(x["nll"]-y["nll"])>1e-6: print("NLL",k,x["nll"],y["nll"],x["max"],y["max"])
