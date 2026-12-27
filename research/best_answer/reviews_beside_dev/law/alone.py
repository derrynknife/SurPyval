"""hf, log_hf, df, log_df alone, the family's by another formula: is it fitted, for every kind of row and window, as ours?"""
import sys; sys.argv=["",0,1,"x",0]; src=open("part.py").read(); exec(src.split("no=0;")[0])
C=collections.Counter()
for fam,disc in (("Weibull",0),("LogNormal",0),("Geometric",1),("Poisson",1)):
    B=getattr(sp,fam); r=np.random.default_rng([9730,disc]); n=30; life=r.geometric(.15,n)+0. if disc else 9*r.weibull(1.7,n)+.3; life[3]*=6
    G=dict(hf=lambda x,*p:B.hf(x,*p)*(1+1e-13),df=lambda x,*p:B.df(x,*p)*(1-1e-13),log_hf=lambda x,*p:anp.log(B.hf(x,*p)),log_df=lambda x,*p:anp.log(B.df(x,*p)))
    i=np.arange(n); u=i%4; Z=r.normal(size=(n,1)); lo,hi=(np.maximum(life-1,0),life+2) if disc else (.8*life,1.2*life); own=r.uniform(1.3,2.5,n)
    for rn,X,c in (("exact",life,0*i),("running",life,np.where(u==0,1,0)),("all",np.c_[np.where(u==1,lo,life),np.where(u==1,hi,life)],np.array([0,2,1,-1])[u])):
        for wn,w in (("none",{}),("both",dict(tl=.1*lo if not disc else np.where(life>2,1.,0.),tr=np.ceil(own*(hi+1))))):
            F={"plain":lambda D:D.fit(X,c=c,**w),"PH":lambda D:sp.PH(D).fit(X,Z=Z,c=c,**w)}
            if not disc: F["Distributional"]=lambda D:sp.Distributional(D).fit(X,Z,c=c,**w); F["AFT"]=lambda D:sp.AFT(D).fit(X,Z=Z,c=c,**w)
            for fn,f_ in F.items():
                def go(D):
                    try: m=f_(D); return round(float(m.neg_ll()),4),str(m.maximum)
                    except Exception as e: return type(e).__name__,str(e)[:230]
                ours=go(B)
                for k in G:
                    g=go(law(B,(k,),G,"class")); ok=isinstance(g[0],float) and isinstance(ours[0],float) and abs(g[0]-ours[0])<2e-4 or g[0]==ours[0]; C["as ours" if ok else "NOT"]+=1
                    if not ok: print(fam,rn,wn,fn,k,ours,g)
print(C)
