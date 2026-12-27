exec(open("sol_one.py").read().split('show("KM"')[0])
def rt(m,**k): return type(m).from_dict(json.loads(json.dumps(m.to_dict(**k))))
m=sp.Weibull.fit(X)
for wd in (False,True): b=rt(m,with_data=wd); print(wd,b.solution.count_optima(),"|",b.solution.count_optima().why,"|",str(b.solution).split("\n")[-1], m.to_dict(with_data=wd).get("optima"))
b2=rt(rt(m)); print("twice",b2.solution.count_optima(), b2.solution.n_optima)
t=sp.Weibull.fit(**THREE)
def three(tag,t):
    for nm,q in (("itself",t),("saved",rt(t)),("saved+data",rt(t,with_data=True)),("scaled",t.rescale_time(24.)),("scaled saved",rt(t.rescale_time(24.)))):
        s=q.solution; c=s.count_optima(); print(tag,nm,"|",c.number,c.how,"|",s.n_optima,len(s.optima),"|",str(s).split("\n")[-2:])
three("before",t); t.solution.count_optima(); three("after",t)
t.params=np.array([30.,1.]); d=t.to_dict(); print("changed", {k:d.get(k) for k in("optima","other_peaks","maximum")}); b=rt(t); print(b.solution, b.solution.optima)
for w in (110,150,190,1000): s=sp.Weibull.fit(X,w=[w,2*w,w,w/2,w]).solution; print(w,s.gap,str(s).split("\n")[3])
print(sp.Weibull.fit([14,17,19,22,25,40],how="MPP",offset=True).solution)
print(sp.KaplanMeier.fit(X).solution.status)
