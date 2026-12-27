import sys,numpy as np,warnings; warnings.simplefilter("ignore"); sys.argv=["",0,1,"x",0]; exec(open("part.py").read().split("no=0;")[0]); np.set_printoptions(precision=5,suppress=True,linewidth=170)
P={"NegativeBinomial":(3.,.4),"Geometric":(.2,),"Poisson":(3.,),"Binomial":None,"BetaGeometric":(3.,2.),"DiscreteWeibull":None}
for fam in ("NegativeBinomial","Poisson","Geometric","BetaGeometric"):
    B=getattr(sp,fam,None)
    if B is None: print("no",fam); continue
    x=np.arange(0.,6); p=P[fam]; print("==",fam,"support",B.support,"sum df",float(np.sum(B.df(np.arange(0.,400),*p))),"df",B.df(x,*p),"hf",B.hf(x,*p),"Hf",B.Hf(x,*p),"hf = df/sf(x-1)?",np.allclose(B.hf(x[2:],*p),B.df(x[2:],*p)/B.sf(x[1:-1],*p)))
    F=funcs(B,1); F0=F; 
    ident=dict(Hf=B.Hf,hf=B.hf,sf=B.sf,ff=B.ff,df=B.df,log_sf=B.log_sf,log_ff=B.log_ff,log_df=B.log_df)
    for nm in ("Hf","sf","Hf hf","sf df"):
        L=law(B,WAYS[nm],ident,"class")
        print("  the family's own, by",nm,{k:bool(np.allclose(getattr(L,k)(x[1:],*p),getattr(B,k)(x[1:],*p),rtol=1e-8)) for k in ("hf","df","log_df","sf","log_ff")},"at 0:",[float(np.round(getattr(L,k)(np.array([0.]),*p)[0],5)) for k in ("hf","df")],"family",[float(np.round(getattr(B,k)(np.array([0.]),*p)[0],5)) for k in ("hf","df")])
