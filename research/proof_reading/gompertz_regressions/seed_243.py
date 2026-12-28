import sys; sys.argv=[sys.argv[0],sys.argv[1],sys.argv[2],sys.argv[3]]; F=sys.argv.pop(1); src=open(F).read().replace("__file__","F").split("want=[")[0]; exec(src); mp.mp.dps=16000
for kd in ("PH","PO"):
    k=next(t for t in A if t.startswith(f"243 {kd} "))
    for t,D in(("dev",B),("0.36",O)): print(k,t,"said %.6f"%D[k][2],"mine",mp.nstr(nll(kd,243,D[k][3]),12))
