import json,glob,numpy as np
L=lambda t:{tuple(r[0]):r[1:] for f in glob.glob(t+"_*.jsonl") for l in open(f) for r in [json.loads(l)] if r!="done"}
A,B=L("d2"),L("dl"); 
print("other families not to the bit:",[k for k in A if k in B and k[0] in("LogNormal","Gamma") and A[k]!=B[k]])
print("not direct and not to the bit:",[(k,B[k][0]["neg_ll"]-A[k][0]["neg_ll"]) for k in A if k in B and k[0] not in("LogNormal","Gamma") and isinstance(B[k][0],dict) and B[k][0]["opt"]!="direct" and A[k]!=B[k] and isinstance(A[k][0],dict)][:40])
import collections
print("weights:",collections.Counter((k[5],B[k][0]["opt"]=="direct") for k in B if k[2]=="rows" and k[3]=="exact" and k[4]=="none" and isinstance(B[k][0],dict) and k[0] in("Weibull","Gumbel","GumbelLEV","Gompertz")))
for k in B:
    if k[2] in("law","regression") and k[1]==0: print(k,A[k][0] if isinstance(A[k][0],str) else (A[k][0]["opt"],A[k][0]["params"],A[k][0]["maximum"]),"|",B[k][0] if isinstance(B[k][0],str) else (B[k][0]["opt"],B[k][0]["params"],B[k][0]["maximum"]))
