import json,sys,numpy as np,collections
for f in sys.argv[1:]:
    R=json.load(open(f)); ok=[r for r in R if r[2]=="ok"]; print("==",f,len(R),"raised",collections.Counter((r[0],r[1],r[3][:60]) for r in R if r[2]!="ok").most_common(3)); e=np.array([[r[3],r[4]] for r in ok]); 
    for k,n in ((0,"value"),(1,"slope")): v=e[:,k]; print(n,"worst %.1e"%np.nanmax(v),"over 1e-6:",int(np.sum(~(v<1e-6))),"over 1e-3:",int(np.sum(~(v<1e-3))))
    for k in (0,1):
        for r in sorted(ok,key=lambda r:-(r[3+k] if r[3+k]==r[3+k] else 1e99))[:6]: print("   ","value" if k==0 else "slope",r[0],r[1],"%.1e %.1e"%(r[3],r[4]),"exact",round(r[5],5),"got",round(r[6],5),"window",["%.6g"%v for v in r[7][:2]],["%.4g"%v for v in r[7][2]],"g %.3g"%(r[7][3]*r[7][4]))
