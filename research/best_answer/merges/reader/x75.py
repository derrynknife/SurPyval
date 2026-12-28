import sys; exec(open("../wt/r5cmp.py").read().split("a,b,d=")[0])
r3,r4,b,d,r2=L("r3"),L("r4"),L("r5"),L("r5","sw2"),L("r3","sw2"); K={tuple(x) for x in json.load(open("../wt/keys.json"))}
M={k for k in b if d[k][2:4]!=b[k][2:4] and len(b[k])==len(d[k])==8 and b[k][3]-d[k][3]>1e-6}
for k in M^K: print(k,"r2",r2[k][2:5],"r3",r3[k][2:5],"r4",r4[k][2:5],"dev",d[k][2:5],"now",b[k][2:5])
for k in ((699,"WPH"),(2035,"WPH"),(1843,"WPH"),(2127,"LogisPO")): print(k,"seconds r2 r3 r4 dev now",[x[k][-1] for x in (r2,r3,r4,d,b)],b[k][2])
