import time; exec(open("run.py").read().split("n=sys.argv[1]")[0])
def prove(y,f,hi,eps,maxn=4e6):
    dom=np.array([y[0]-20,y[-1]+20,1e-9,hi]); out=np.zeros(4); t=time.time()
    s=L.bb(ptr(y),len(y),ctypes.c_double(f),ctypes.c_double(eps),ptr(dom),ctypes.c_long(int(maxn)),ptr(out)); return ("proven" if s>0 else "NOT, stopped"),abs(s),"%.1f s"%(time.time()-t)
y80=np.sort(np.log(x)); y20=np.sort(np.log(np.r_[x[:10],x[40:50]]))
for nm,y in (("20",y20),("80",y80)):
    f=best(y,np.random.default_rng(0),20)[0][0]
    print(nm,"eps .1",prove(y,f,50,.1),"eps .01",prove(y,f,50,.01),"shapes to 1000",prove(y,f,1000,.1),"| must fail (0.5 too low):",prove(y,f-.5,50,.1,5e5))
