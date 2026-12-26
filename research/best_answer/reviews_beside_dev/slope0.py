"""Refused samples of endn.py (Crow-AMSAA): is theta = 0 an ordinary peak, i.e. sum (n - A)^2 - n < 0 at the best fit without a frailty? If so the refusal missed one."""
import numpy as np,warnings,re; warnings.simplefilter("ignore")
src=open("endn.py").read(); src=src.split("    kw=dict(tl=tl)")[0].replace("int(sys.argv[1])","48").replace("from common import run; ","")
src+='''
    if kind!="two at end": continue
    X,I,C=np.array(x),np.array(i),np.array(c); late=s%4==0; t0=.1*np.array([X[I==g].max() for g in range(G)]) if late else np.zeros(G)
    m=CrowAMSAA.fit(x,i,c,**(dict(tl=tl) if late else {})); a,b=m.params; T=np.array([X[I==g].max() for g in range(G)]); n=np.array([(C[I==g]==0).sum() for g in range(G)]); A=(T/a)**b-(t0/a)**b
    v=((n-A)**2-n).sum()/2
    try: f=CrowAMSAA.fit(x,i,c,frailty="gamma",**(dict(tl=tl) if late else {})); st=(f.maximum,f.theta)
    except Exception as e: st="REFUSED"
    print(s,"n",n.tolist(),"slope in theta at 0: %.3f"%v,st,"MISSED" if st=="REFUSED" and v<-1e-6 else "")
'''
exec(src)
