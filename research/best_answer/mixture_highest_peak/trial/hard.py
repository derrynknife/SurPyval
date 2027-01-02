import time; exec(open("run.py").read().split("n=sys.argv[1]")[0])
def prove(y,f,hi,eps,maxn=4e6):
    dom=np.array([y[0]-20,y[-1]+20,1e-9,hi]); out=np.zeros(4); t=time.time()
    s=L.bb(ptr(y),len(y),ctypes.c_double(f),ctypes.c_double(eps),ptr(dom),ctypes.c_long(int(maxn)),ptr(out)); return ("proven" if s>0 else "NOT, stopped"),abs(s),"%.1f s"%(time.time()-t)
import sys
r=np.random.default_rng(7); g=lambda *p:np.concatenate([sp.Weibull.qf(r.random(k),a,b) for k,a,b in p])
sets={"one Weibull, 40":g((40,50,2.)),"close, 25+25 (30,2)/(60,3)":g((25,30,2.),(25,60,3.)),"early failures 8+32 (20,.8)/(100,4)":g((8,20,.8),(32,100,4.)),"10 units (30,3)/(100,5)":g((5,30,3.),(5,100,5.))}
for k in range(int(sys.argv[1]),len(sets),2):
    nm=list(sets)[k]; y=np.sort(np.log(np.round(sets[nm],2))); B=best(y,np.random.default_rng(0),30,50.); f=B[0][0]; o=minimize(lambda p:-(p[1]+p[1]*(y-p[0])-np.exp(p[1]*(y-p[0])))[None].sum()+len(y)*(p[1]-np.log(p[1])) if p[1]>0 else 1e9,[y.max(),1.],method="Nelder-Mead")
    print(nm,"best peak %.3f above one Weibull"%(f+o.fun),"shapes",np.round(np.exp([B[0][1][2],B[0][1][4]]),2),"next",[round(v-f,2) for v in sorted({round(b,2) for b,_ in B},reverse=True)[1:4]],"|",prove(y,f,50,.1,8e6),flush=True)
