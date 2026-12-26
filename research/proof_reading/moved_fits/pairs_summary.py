import json,sys,collections,glob
R={"verified":4,"not proven":3,"local maximum":2,"unverified":1,"no finite maximum":2,"not applicable":0}
C=collections.Counter(); T=[0,0]; n=0
for f in sorted(glob.glob("dev.*.json")):
    a=json.load(open(f)); b=json.load(open(f.replace("dev.","a.")))
    assert len(a)==len(b),(len(a),len(b))
    for u,v in zip(a,b):
        assert u[:3]==v[:3]; n+=1; T[0]+=u[8]; T[1]+=v[8]
        if (u[4] is None)!=(v[4] is None): print("REFUSED ONE",u[:4],u[4],str(u[5])[:120],"->",v[3],v[4],str(v[5])[:160]); continue
        if u[4] is None:
            if u[3]!=v[3] or u[5]!=v[5]: C["refused both, other words"]+=1; print("WORDS",u[:3],u[5][:110],"->",v[5][:110])
            continue
        d=v[4]-u[4]
        if abs(d)>1e-7*(1+abs(u[4])): print("LL",u[:4],"%.7g -> %.7g"%(u[4],v[4]),v[3],"WORSE" if d>0 else "better")
        if u[3]!=v[3]: C[u[3]+" -> "+v[3]]+=1; 
        if R.get(v[3],0)<R.get(u[3],0): print("LABEL DOWN",u[:4],v[3],u[4],"gap",u[6],v[6],v[7])
        if u[7]!=v[7] and u[3]==v[3]: C["warnings differ"]+=1; print("WARN",u[:3],[q for q in u[7] if q not in v[7]],"->",[q for q in v[7] if q not in u[7]])
        if v[8]>3*u[8]+.5: print("SLOW",u[:3],u[8],v[8])
print(n,"pairs",dict(C),"seconds",T)
