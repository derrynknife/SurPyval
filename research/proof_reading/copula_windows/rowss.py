import json,sys,numpy as np,collections
R=sum((json.load(open(f"{sys.argv[1]}_{k}.json")) for k in range(1,5)),[]); S=[r for r in R if any(r[12])]; print(len(R),"rows, with small parts",len(S),"unknown",sum(not r[11] for r in S))
for nm,Q in (("small",S),("others",[r for r in R if not any(r[12])])):
    e=np.array([abs(r[9]-r[8])/max(1,abs(r[8])) if r[11] else np.nan for r in Q]); print(nm,"known: over 1e-9",np.sum(e>1e-9),"over 1e-6",np.sum(e>1e-6),"over .01",np.sum(e>.01),"worst",np.nanmax(e))
    B=sorted([(x,r) for x,r in zip(e,Q) if x>1e-7],key=lambda t:-t[0])
    for x,r in B[:9 if nm=="small" else 4]: print("  %.1e"%x,r[0],"%.4g"%r[1],r[2],r[3],"exact %.8g got %.8g"%(r[8],r[9]),"mass of range, window",[["%.1e"%v if v is not None else None for v in q] for q in r[13]],r[4],[["%.3g"%v for v in q] for q in r[5]],[["%.6g"%v for v in q] for q in r[7]])
U=[r for r in S if not r[11]]; print("unknown by family",collections.Counter((r[0],r[2]) for r in U)); 
for r in sorted(U,key=lambda r:-abs(r[10]-r[8]) if np.isfinite(r[10]) else -1e9)[:8]: print("  ",r[0],"%.4g"%r[1],r[2],r[3],"exact %.6g, what the fit takes %.6g"%(r[8],r[10]),[["%.1e"%v if v is not None else None for v in q] for q in r[13]])
