"""Fixed samples START..STOP of one kind, decided by certify.py, a line each: python table.py KIND START STOP (KIND: ordinary, small, odd)."""
import json, sys, time
from certify import certify
from samples import odd, ordinary, small
kind,start,stop=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
for k in range(start,stop):
    name,data=dict(odd=odd,small=small,ordinary=ordinary)[kind](k)
    if name not in("Normal","LogNormal"): continue
    t=time.perf_counter(); verdict,value,i=certify(name,**data)
    print(json.dumps([kind,k,name,verdict,None if value is None else float(value),i.get("law"),"reached" in i,round(time.perf_counter()-t,2),sum(i["count"].values()) if "count" in i else 0]))
