import pickle,numpy as np,collections
A,B=(pickle.load(open(f"cb_{d}.pkl","rb")) for d in("cbib","cbi")); K=sorted(set(A)&set(B)); C=collections.Counter(); T=[0,0]
for s in K:
    a,b=A[s],B[s]
    if a[0]=="fit" or b[0]=="fit": C["fit refused, same" if a==b else "FIT DIFFERS"]+=1; continue
    th=dict(zip(b[0]["names"],b[0]["params"]))["theta"]; C["fits","theta<=30" if th<=30 else "theta>30"]+=1; tag="%d %s %s th %.3g big %g U %g al %g %s %s"%(s,b[0]["lat"],b[0]["mode"],th,b[0]["big"],b[0]["U"],b[0]["al"],b[0]["bd"],b[0]["label"])
    for i in b[1]:
        if i=="sf": 
            if a[1][i]!=b[1][i]: print("SF DIFFERS",tag,a[1][i],b[1][i])
            continue
        if i=="mean":
            for me,x,y in zip(("lr","wald","boot","lr nan","wald nan"),a[1][i],b[1][i]):
                C["mean "+me,"same" if repr(x)==repr(y) else "changed"]+=1
                if isinstance(y[0],str) or np.any(np.isfinite(y[0])): print("MEAN",me,tag,x,y)
            continue
        x,y=a[1][i],b[1][i]; T[0]+=x[3]; T[1]+=y[3]
        same=repr(x[0])==repr(y[0]) and x[2]==y[2]; C["param","theta<=30" if th<=30 else "theta>30","same" if same else "changed"]+=1
        off=lambda q:[None if d is None else round(float(d),4) for d in q[1]]
        for nm,q in(("base",x),("new",y)):
            for d in q[1]:
                if d is not None: C[nm,"theta>30" if th>30 else "theta<=30","end too near" if d<-1e-3 else "end too far" if d>1e-3 else "end right"]+=1
        if not same or any(d is not None and abs(d)>1e-3 for d in y[1]): print("CH" if not same else "  ",tag,i,x[0],off(x),"->",y[0],off(y),"| said",[w[:60] for w in x[2]],[w[:60] for w in y[2]],"%.1f %.1f s"%(x[3],y[3]))
for k,v in C.items(): print(k,v)
print("seconds",T)
