import numpy as np,surpyval as sp,warnings,sys,pickle; warnings.simplefilter("ignore"); new="x1" in sp.__file__; res={}
for i in range(70):
    q=np.random.default_rng([77,i]); n=int(q.choice([20,60])); s=float(q.choice([.15,.4])); d=float(q.choice([.5,1.5])); L=np.log(1/q.random(2*n)-1)*s+np.r_[np.zeros(n),np.full(n,d)]+1; c=(q.random(2*n)<float(q.choice([0,.3])))*1
    for nm,x in(("LogLogistic",np.exp(L)),("Logistic",L*10)):
        F=getattr(sp,nm)
        for l,f in(("mix",lambda:sp.MixtureModel(F,m=2).fit(x,c=c)),("lfp",lambda:F.fit(np.where(c==1,x.max()*1.0,x),c=c,lfp=True))):
            try: m=f(); res[i,nm,l]=(float(m.neg_ll()),str(m.maximum))
            except Exception as e: res[i,nm,l]=(type(e).__name__,"")
    if i<25:
        a,b=np.exp(L),q.random(2*n)*3
        for G in("LogLogistic",):
            try: m=sp.Equivalence(getattr(sp,G)).fit(np.column_stack([a,b]),c=c); res[i,G,"eq"]=(float(m.neg_ll()),str(m.maximum))
            except Exception as e: res[i,G,"eq"]=(type(e).__name__+str(e)[:60],"")
    y=q.normal(5,2,40); cc=q.choice([0,0,1,-1,2],40); hi=np.where(cc==2,y+.5,y); m=sp.Normal.fit(np.column_stack([y,hi]),c=cc); res[i,"N"]=(m.params.tolist()+m.covariance().ravel().tolist(),str(m.maximum))
f=sys.argv[1]
if not new: pickle.dump(res,open(f,"wb"))
else:
    o=pickle.load(open(f,"rb")); print("Normal to the bit",all(o[k]==res[k] for k in res if k[1]=="N"))
    ks=[k for k in res if k[1]!="N"]; print("same kind of answer",sum(type(o[k][0])==type(res[k][0]) for k in ks),"of",len(ks)); bad=[(k,o[k],res[k]) for k in ks if isinstance(res[k][0],float) and isinstance(o[k][0],float) and abs(res[k][0]-o[k][0])>1e-6]; print("moved",bad[:12],len(bad)); print("labels",[(k,o[k],res[k]) for k in ks if o[k][1]!=res[k][1]][:10]); print([o[k] for k in ks if k[2]=="eq"][:2])
