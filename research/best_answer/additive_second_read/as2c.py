import pickle,sys,math
for p in sys.argv[1:]:
    a=pickle.load(open(f"as2_as{p}.pkl","rb")); b=pickle.load(open(f"as2_asb{p}.pkl","rb")); print(p,len(a),"fits; errors",sum(isinstance(v[0],str) for v in a.values()),sum(isinstance(v[0],str) for v in b.values()))
    print(" time branch %.0f base %.0f"%(sum(v[1] for v in a.values()),sum(v[1] for v in b.values())))
    w=[(a[k][0][0]-b[k][0][0],k,a[k][2:],a[k][0][1],b[k][0][1]) for k in a if not isinstance(a[k][0],str) and not isinstance(b[k][0],str)]
    print(" differ at all",sum(x[0]!=0 for x in w)," errors differ",sum(isinstance(a[k][0],str)!=isinstance(b[k][0],str) for k in a)," label differs",sum(x[3]!=x[4] for x in w))
    for x in sorted(w,key=lambda t:-abs(t[0]))[:8]: print("  ",x)
