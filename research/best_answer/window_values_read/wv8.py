import pickle,glob,numpy as np,collections
C=collections.Counter(); T=np.zeros(2)
for f in glob.glob("wv7_*.pkl"):
    O,past=pickle.load(open(f,"rb"))
    for s,((nm,kw,y),((v,t,u,p),(w,t2,_,_))) in sorted(O.items()):
        C["samples"]+=1; C["offset" if kw.get("offset") else "no offset"]+=1; C["formulas used"]+=u>0; C["samples with an offset past a row"]+=p>0; T+=[t,t2]
        if isinstance(v,str) or isinstance(w,str): C["fit refused" if v==w else "REFUSAL DIFFERS"]+=1; continue
        for k in v:
            if isinstance(v[k],str) or isinstance(w[k],str) or k.endswith("said"): same=v[k]==w[k]
            else: same=np.allclose(v[k],w[k],rtol=1e-5,atol=1e-9,equal_nan=True)
            C["same" if same else "DIFFERS"]+=1
            if not same: print(s,nm,"offset" if kw.get("offset") else "",k,v[k],w[k])
    print(f,[q for q in past[:4]])
print(C,T)
