import warnings; warnings.simplefilter("ignore")
import sys; P=sys.argv[1]; sys.argv=["",'9','G','/dev/null','0']
import numpy as np, mpmath as mp, pickle; exec(open("gz1.py").read()); mp.mp.dps=700
x,Z,d,f=data(int(P));  print(len(x),f)
for src,nm in(("r36","PH"),("gz","PH")):
    c=pickle.load(open(f"g_{src}G{int(P)//1000}.pkl","rb"))
    a,b,*be=[mp.mpf(v) for v in c[int(P),nm][0][2]]; L=mp.mpf(0)
    H0=lambda t:b/a*mp.expm1(a*t)
    for j in range(len(x)):
        ph=mp.exp(sum(mp.mpf(float(z))*q for z,q in zip(Z[j],be)))
        S0=lambda t:mp.exp(-ph*H0(t)) if nm=="PH" else ph*mp.exp(-H0(t))/(1-mp.exp(-H0(t))+ph*mp.exp(-H0(t)))
        t,l,r=[mp.mpf(float(v)) for v in(x[j],d["tl"][j],d["tr"][j])]; h=b*mp.exp(a*t)
        den=S0(l)-S0(r); num=(ph*h*S0(t) if nm=="PH" else h/(1-mp.exp(-H0(t))+ph*mp.exp(-H0(t)))*S0(t)) if d["c"][j]==0 else S0(l)-S0(t); L+=mp.log(num/den)
    print(nm,"60 digits",float(-L),"0.36 said",c[int(P),nm][0][:2])
