"""Whole log-likelihoods of cfit.py's fits at their parameters, from the CDF in 800 digits."""
import sys; mpath=sys.argv[1]; which=[int(v) for v in sys.argv[2].split(",")]; sys.path.append(mpath)
src=open("rows.py").read().split("r=np.random")[0].replace("DG=int(sys.argv[5]) if len(sys.argv)>5 else 800","DG=800"); exec(src)
c0=open("cfit.py").read(); body=c0[c0.index("    r=np.random"):c0.index("how=[")]; F=[Clayton,Frank,Gumbel,None,Joe]; Mg=["Weibull","LogNormal","Gompertz"]
res={r[0]:r for k in (0,1) for r in json.load(open(f"g_cw_{k}.json"))}; dv={r[0]:r for k in (0,1) for r in json.load(open(f"g_dv_{k}.json"))}
for i in which:
    ns=dict(np=np,i=i,F=F,Mg=Mg); exec("if 1:\n"+body.rstrip().rstrip(";"),ns); x,c,t,Z,xl,xr=(ns[k] for k in ("x","c","t","Z","xl","xr"))
    def tot(rec):
        par=rec[4]; name=rec[1].split()[0]; th=par[0][0]; C=cdf(name,th,0); s=0; box=lambda A,B:C(A[1],B[1])-C(A[0],B[1])-C(A[1],B[0])+C(A[0],B[0])
        for q in range(len(x)):
            E=[];w=[];sc=M(1)
            for d in (0,1):
                p=[M(float(v)) for v in par[1+d]]; k=p[0:2]; phi=mp.exp(p[2]*M(float(Z[q,0]))) if len(p)>2 else M(1)
                H=(lambda y:phi*(M(float(y))/k[0])**k[1]) if "Weibull" in rec[1] else (lambda y:phi*k[1]/k[0]*mp.expm1(k[0]*M(float(y))))
                h=(lambda y:phi*k[1]/k[0]*(M(float(y))/k[0])**(k[1]-1)) if "Weibull" in rec[1] else (lambda y:phi*k[1]*mp.exp(k[0]*M(float(y))))
                Ff=lambda y:-mp.expm1(-H(y)) if y>0 else M(0); FF=Ff(x[q,d]); code=c[q,d]
                if code==0: e=min(FF,1-FF)*M(10)**-60; E.append((FF-e,FF+e)); sc*=h(x[q,d])*mp.exp(-H(x[q,d]))/(2*e)
                else: E.append((FF,M(1)) if code==1 else (Ff(xl[q,d]),Ff(xr[q,d])))
                w.append((Ff(t[q,d,0]),M(1) if t[q,d,1]==np.inf else Ff(t[q,d,1])))
            s-=mp.log(sc*box(*E)/box(*w))
        return float(s)
    print(i,res[i][1],"now",res[i][3],"exact there",tot(res[i]),"| dev",dv[i][3],"exact there",tot(dv[i]) if dv[i][2]!="unverified" else "")
