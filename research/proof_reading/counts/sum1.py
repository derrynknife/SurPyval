import json,collections
from fractions import Fraction as Q
A,B,D=(json.load(open(f"o_{t}.json")) for t in ("c1","c2","dev")); short=lambda r:(r[-4],(r[-1] or "")[:0]+("no single" if r[-1] and "no single best" in r[-1] else (r[-1] or "")[60:120])); C=collections.Counter()
for p,q,o in zip(A,B,D):
    if len(q)==11 and q[1]=="whole":
        _,_,m,e,d,a,b=q[:7]; th=None if not(a and b) else ("curve" if Q(a,a+b)>Q(m-e,d-e) else "none"); C[q[0],"share",("above" if th=="curve" else "even or below") if th else ("all" if a else "none failed"),"was",short(p),"now",short(q)]+=1
    else: print(q[:-4],"| dev",short(o),"| before",short(p),"| now",short(q),q[-2])
[print(v,k) for k,v in sorted(C.items(),key=str)]
