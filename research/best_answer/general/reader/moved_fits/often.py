import sys; a,b=int(sys.argv[1]),int(sys.argv[2])
exec(open("ra_defs.py").read())
for s in range(a,b):
    x,c,z=dat(s)
    if z.mean()>250 : pass
    for q in ("LogNormal","Logistic","Normal","LogLogistic"): rec("PH "+q,lambda:sp.PH(D(q)).fit(x,Z=z[:,None],c=c),s,"")
