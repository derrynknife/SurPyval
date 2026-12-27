import sys; src=open("rows.py").read().split("r=np.random")[0].replace("DG=int(sys.argv[5]) if len(sys.argv)>5 else 800","DG=1500"); exec(src)
from surpyval.multivariate.parametric.copula import _scores as Sc
R=sum((json.load(open(f"a_{k}.json")) for k in range(1,5)),[]); F=json.load(open("a_far.json")); r=[r for r,f in zip(R,F) if abs(f[0]-r[8])>1][0]; print(r[:9]); ms=[(W if t=="W" else G)(*p) for t,p in zip(r[4],r[5])]; th=r[1]
F0=[m.F(p[0]) for m,p in zip(ms,r[6])]; f=[mp.log(m.f(p[0])) for m,p in zip(ms,r[6])]; w=[(m.F(q[0]),M(1) if q[1]==np.inf else m.F(q[1])) for m,q in zip(ms,r[7])]
print("F",[mp.nstr(v,6) for v in F0],"log f",[mp.nstr(v,12) for v in f],"package log f",[float(np.log(m.m.df(p[0]))) for m,p in zip(ms,r[6])],[float(m.m.log_df(p[0])) if hasattr(m.m,"log_df") else None for m,p in zip(ms,r[6])]); print("window mass log",[mp.nstr(mp.log(b-a),12) for a,b in w])

for dg in (400,800,1500,3000):
    mp.mp.dps=dg; ms=[(W if t=="W" else G)(*p) for t,p in zip(r[4],r[5])]; C=cdf("Joe",th,0); A=[]
    for m,p in zip(ms,r[6]): v=m.F(p[0]); h=min(v,1-v)*M(10)**-60; A.append((v-h,v+h,h))
    box=C(A[0][1],A[1][1])-C(A[0][0],A[1][1])-C(A[0][1],A[1][0])+C(A[0][0],A[1][0]); print(dg,"log density by a box",mp.nstr(mp.log(abs(box)/(4*A[0][2]*A[1][2])),10))
a=(1-ms[0].F(r[6][0][0])); b=1-ms[1].F(r[6][1][0]); t=M(th); s0=a**t; q=b**t; S=s0+q-s0*q
c=S**(1/t-2)*(a*b)**(t-1)*(t-1+S)  # Joe's density in closed form
print("closed form",mp.nstr(mp.log(c),12),"so the row is",mp.nstr(mp.log(c)+mp.log(ms[0].f(r[6][0][0]))+mp.log(ms[1].f(r[6][1][0]))-mp.log(1-ms[1].F(r[7][1][0]))+0,12),"(first window all)")
