from ind import *; import itertools
A={tuple(json.loads(l)[0]):json.loads(l)[1:] for t in ("d9_0","d9_1") for l in open(t+".jsonl") if "done" not in l[:9]}
B={tuple(json.loads(l)[0]):json.loads(l)[1:] for t in ("reh_0","reh_1") for l in open(t+".jsonl") if "done" not in l[:9]}
def fc(fam,P,Z,pt=False):  # model params as reported: a,b,p at Z=0, coefs [a, lfp_p] order found by matching
    a,b,p,g1,g2=P; out=[]
    for ca,cp in ((g1,g2),(g2,g1)):
        for sa in (1,-1):
            for sp_ in (1,-1):
                aa=a+sa*ca*Z if fam=="LogNormal" else a*np.exp(sa*ca*Z); lg=np.log(p/(1-p)) if 0<p<1 else 40.; pp=special.expit(lg+sp_*cp*Z); out.append((lambda t,aa=aa,pp=pp:pp*(1-S_(fam,t,aa,b))))
    return out
for k in (("LogNormal",0,"running+found","left one",1.0,"cure"),("LogNormal",0,"running+found","left own",1.0,"cure"),("LogNormal",0,"running+found","left some",1.0,"cure"),("Gamma",1,"running+found","left one",1.0,"cure"),("Gamma",1,"running+found","left own",1.0,"cure"),("LogLogistic",0,"running+found","left own",1.0,"cure"),("Weibull",1,"running+found","left own",1.0,"cure")):
    x,c,tl,tr,Z=data(k[0],k[1],k[2],k[3]); print(k[0],k[1],k[3])
    for nm,D in (("dev",A),("reh",B)):
        v=[round(-nll(F,x,c,tl,tr),5) for F in fc(k[0],D[k][3],Z)]; print("  ",nm,"says",round(D[k][0],5),D[k][1],"written out",v)
    r=np.random.default_rng(6); best=[]
    def f(q):
        a,b,p=cure(k[0],q,Z); a=a+q[4]*Z if k[0]=="LogNormal" else a*np.exp(q[4]*Z); return nll(lambda t:p*(1-S_(k[0],t,a,b)),x,c,tl,tr)
    for _ in range(50):
        m=minimize(f,[r.normal(1.5,1.5),r.normal(0,1.5),r.normal(1,2),r.normal(),r.normal()],method="Nelder-Mead",options=dict(maxiter=6000,maxfev=6000,xatol=1e-7,fatol=1e-9)); m=minimize(f,m.x,method="Nelder-Mead",options=dict(maxiter=6000,maxfev=6000,xatol=1e-8,fatol=1e-10)); best.append((round(-m.fun,4),*np.round(m.x,3)))
    best.sort(reverse=True); print("   searched:",[tuple(float(u) for u in b) for b in best[:2]],"levels",sorted({float(round(b[0],3)) for b in best})[-7:],flush=True)
