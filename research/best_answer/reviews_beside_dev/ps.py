import sys,numpy as np
from common import run,frail_sample; from surpyval import CoxFrailty
cases=[]
for s in range(1000,1000+int(sys.argv[1])):
    r,G,g,N,Z,x,c=frail_sample(s); n=r.integers(1,4,N)
    if G==1: continue
    f=("positive_stable","inverse_gaussian")[s%2]; cases.append((f"{s} cox {f} G{G}",lambda x=x,Z=Z,c=c,g=g,n=n,f=f: CoxFrailty.fit(x,Z=Z,c=c,groups=g,n=n,family=f,tie_method="breslow")))
run(cases,sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
