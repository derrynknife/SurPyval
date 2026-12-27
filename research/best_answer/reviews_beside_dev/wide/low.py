exec(open("widec.py").read().split("m=int(")[0])
for k in sorted(S["LOWER"]+S["MPS LOWER"]+S["NOW AN ERROR"],key=lambda k:(k[2],str(k))): print(k,"|",A[k][0],A[k][1],bool(A[k][4]),np_(A[k][3]) if 0 else [float("%.4g"%v) for v in A[k][3]],"|",B[k][0],B[k][1],bool(B[k][4]),[float("%.4g"%v) for v in (B[k][3] or [])])
