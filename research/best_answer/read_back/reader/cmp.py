import json; from collections import Counter
J=lambda f:json.load(open("../wt/rb/"+f+".json")); new,old,nn,no,do,on,oo=map(J,("new","old","nn","no","do","on","oo"))
RANK={"not known":0,"exists":1,"proven":2}
def look(title,A,B,keys,drop=("repr",)):
    C=Counter(); ex={}
    for k,a,b in zip(keys,A,B):
        if a is None or b is None: continue
        for f in a:
            if a[f]!=b.get(f):
                x,y=a[f],b.get(f)
                if f in("gap","aic","cb","sf","pcb") and not isinstance(x,str) and not isinstance(y,str) and x is not None and y is not None:
                    u,v=[q if isinstance(q,list) else [q] for q in(x,y)]
                    if len(u)==len(v) and all(p==q or abs(p-q)<=1e-9*max(1,abs(p)) for p,q in zip(u,v)): continue
                if isinstance(x,str) and isinstance(y,str) and f=="cb" : pass
                t=(f,x[0]+">"+y[0] if f=="check" and isinstance(x,list) and isinstance(y,list) else ""); C[t]+=1; ex.setdefault(t,[]).append((k[:5],x,y))
    print("##",title,sum(1 for a in A if a)); [print("  ",t,n,*[str(e)[:520] for e in ex[t][:2]],sep="\n      ") for t,n in C.most_common()]
full=[(o,r) for o,r in zip(new,nn) if o[4]]
look("fresh against read back, with data",[o[6] for o,_ in full],[r[0] for _,r in full],[o for o,_ in full])
i=[k for k,o in enumerate(new) if not o[4]]
up=[(new[k][:4],new[k-1][6]["check"],nn[k][0]["check"]) for k in i if isinstance(nn[k][0]["check"],list) and isinstance(new[k-1][6]["check"],list) and RANK.get(nn[k][0]["check"][0],9)>RANK.get(new[k-1][6]["check"][0],9)]
print("without data, claims more than the fit:",len(up),up[:3]); print("without data:",Counter((new[k-1][6]["check"][0],nn[k][0]["check"][0],nn[k][0]["check"][1][:60]) for k in i if isinstance(nn[k][0]["check"],list) and isinstance(new[k-1][6]["check"],list)).most_common(9))
print("second saving the same:",sum(o[5]==r[1] for o,r in zip(new,nn)),len(new))
look("0.36's files: dev against new",[r[0] for r in do],[r[0] for r in no],old)
print("0.36 on new files: same as it reads its own?"); key=lambda o:tuple(map(str,o[:5])); O={key(o):r for o,r in zip(old,oo)}; m=[(o,O[key(o)][0],r[0]) for o,r in zip(new,on) if key(o) in O]
print("errors",sum(isinstance(r[0],str) for r in on)); look("0.36 reading its own / the new files",[a for _,a,_ in m],[b for *_,b in m],[o for o,*_ in m])
