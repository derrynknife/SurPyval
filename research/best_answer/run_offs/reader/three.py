import sys; sys.argv=["x"]; exec(open("../wt/backpeak.py").read().split('if __name__=="__main__"')[0])
for key in ((416,"WPH"),(425,"GumPH"),(672,"WPH")):
    k,_=data(key[0]); f,d=model(k,key[1]); q=b[key]; u=coords(key[1],q[4]); r=np.random.default_rng([key[0],11]); n_=len(u)
    B=min((minimize(f,u*r.uniform(-.2,1.3,n_)+r.normal(size=n_)*3,method="Nelder-Mead",options=dict(maxiter=4000,maxfev=4000,xatol=1e-7,fatol=1e-10,adaptive=True)) for _ in range(60)),key=lambda z:z.fun)
    c=climb(f,B.x); print(key,q[3],-B.fun,B.x,-c.fun,c.x)
