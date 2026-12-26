"""Data at the edges, repair models and their regressions; both trees."""
import sys,numpy as np
from common import run; from surpyval import LogNormal,Gamma,Exponential; from surpyval.recurrent import *
cases=[]
for s in range(int(sys.argv[1])):
    r=np.random.default_rng([4413,s]); G=int(r.integers(1,7)); kind=["one failure each, at the end","one failure, then watched","alike","gaps alike in an item","no failure in some","two failures, last at end"][s%6]; x,c,i,z=[],[],[],[]
    for k in range(G):
        L=float(np.round(r.uniform(5,50),1))
        if kind[:13]=="one failure e": t=[L]; d=[0]
        elif kind[:13]=="one failure, ": t=[L,L*2]; d=[0,1]
        elif kind=="alike": t=[10.,25.,30.]; d=[0,0,1]
        elif kind[:4]=="gaps": t=[L,2*L,3*L]; d=[0,0,int(k%2)]
        elif kind[:2]=="no": t=[L] if k%2 else [L,1.7*L]; d=[1] if k%2 else [0,0]
        else: t=[L,1.5*L+k]; d=[0,0]
        x+=t; c+=d; i+=[k]*len(t); z+=[[float(k%2)]]*len(t)
    a=(x,i,c); az=(x,z,i,c)
    for n,F in (("K1",lambda:GeneralizedRenewal),("ARA",lambda:ARA),("ARI",lambda:ARI),("G1",lambda:GeneralizedOneRenewal)): cases.append((f"{s} {n} {kind}|G{G}",lambda F=F,a=a: F().fit(*a)))
    cases.append((f"{s} K2 {kind}|G{G}",lambda a=a:GeneralizedRenewal.fit(*a,kijima="ii"))); cases.append((f"{s} ARAinf {kind}|G{G}",lambda a=a:ARA.fit(*a,m=np.inf))); cases.append((f"{s} K1gam {kind}|G{G}",lambda a=a:GeneralizedRenewal.fit(*a,dist=Gamma))); cases.append((f"{s} K1ln {kind}|G{G}",lambda a=a:GeneralizedRenewal.fit(*a,dist=LogNormal))); cases.append((f"{s} K1exp {kind}|G{G}",lambda a=a:GeneralizedRenewal.fit(*a,dist=Exponential)))
    for n,F in (("PK1",ProportionalIntensityRenewal),("PARA",ProportionalIntensityARA),("PARI",ProportionalIntensityARI),("PG1",ProportionalIntensityG1Renewal)): cases.append((f"{s} {n} {kind}|G{G}",lambda F=F,az=az: F.fit(*az)))
run(cases,sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
