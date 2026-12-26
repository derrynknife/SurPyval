import json,sys,time; from arbw import *
rows=[]
for line in open("rec_large.jsonl"):
    for r in json.loads(line)[5]:
        if r and r not in rows and not(r[3]<=.1205 and r[2]>.0195): rows.append(r)
part=int(sys.argv[1]); rows=rows[part::2]; bad=[]; n=c=0
for r in rows:
    k=cover((r[1],*r[2:6],r[6],r[6]+r[7],B(*r[8:10]),B(*r[10:12]),own if r[4]>=.6 else None),0,18)
    if k is None: bad.append(r)
    else: n+=1; c+=k
    print(part,n,c,len(bad),flush=True)
print(part,"boxes",len(rows),"T > 0 on all of",n,"pieces",c,"not",bad,flush=True)
