import json,numpy as np,sys; sys.path.insert(0,"../wt/cr"); from collections import Counter; from ev import data
J=lambda f:json.load(open(f"../wt/cr/{f}.json")); S=lambda v:json.dumps(v)
def cm(t,A,B,skip=()):
    C=Counter(); ex={}
    for s,((a,da),(b,db)) in enumerate(zip(A,B)):
        for f in sorted(set(a)|set(b)):
            if f.split("|")[0] in skip: continue
            if S(a.get(f))!=S(b.get(f)): g=f.split("|")[0]+("|cause" if "|" in f and not f.endswith("None") else ""); C[g]+=1; ex.setdefault(g,(s,str(a.get(f))[:200],str(b.get(f))[:200]))
        if S(da)!=S(db): C["dict"]+=1
    print("##",t); [print("  ",g,n,ex.get(g)) for g,n in C.most_common()]
nd,nn,nk,dn,dk,dd=map(J,("new_def","new_na","new_km","dev_na","dev_km","dev_def"))
cm("new default = new Kaplan-Meier",nd,nk); cm("Nelson-Aalen: dev / new",dn,nn); cm("Kaplan-Meier: dev / new",dk,nk); cm("dev default / new default",dd,nd)
bad=Counter(); mx=Counter(); fin=Counter()
for nm,A in(("KM",nk),("NA",nn)):
    for s,(o,_) in enumerate(A):
        if "ERR" in o: continue
        q=np.array(o["q"]); 
        for f in [z for z in o if z.startswith("df|")]:
            if isinstance(o[f],str): bad[nm,"df refused",o[f][:90]]+=1; continue
            v=f.split("|")[1]; k,sup=data(s); X=np.unique(np.asarray(k.get("x",k.get("xl")),float)); d=np.array(o[f],float); sf=np.array(o["sf|"+v],float); at=np.isin(q,X)
            # the drop at each observed time from the query before; q has x+.3 between
            dr=-np.diff(np.r_[1,sf]); w=np.where(at)[0]; jump=np.array([ (1 if i==0 else sf[i-1])-sf[i] for i in w]); e=np.nanmax(np.abs(jump-d[w])) if len(w) else 0; mx[nm]=max(mx[nm],e); bad[nm,"drop wrong"]+=e>1e-12
            c=abs(np.nansum(d[w])-(1-sf[-1])); fin[nm]=max(fin[nm],c)
            if v=="None" and nm=="KM":
                i=sum(np.array(o[z],float) for z in o if z.startswith("iif|")); mx["iif sum"]=max(mx["iif sum"],np.nanmax(np.abs(i-d))); I=sum(np.array(o[z],float) for z in o if z.startswith("cif|")); mx["sf+cif"]=max(mx["sf+cif"],np.nanmax(np.abs(I+sf-1)))
print(dict(bad),dict(mx),"masses add to ff",dict(fin))
