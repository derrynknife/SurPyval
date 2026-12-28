import pickle,glob,sys
for g in sys.argv[1:]:
    T=0;O=[]
    for f in glob.glob(g): t,o=pickle.load(open(f,"rb")); T+=t;O+=o
    print(g,"tried",T,"(at last hit) used",len(O),"n:",sorted({x[2] for x in O}),"q:",sorted({x[3] for x in O}))
    print("  time short %.0f full %.0f"%(sum(x[6][2] for x in O),sum(x[7][2] for x in O)))
    for x in O:
        if isinstance(x[6][0],str) or isinstance(x[7][0],str) or abs(x[6][0]-x[7][0])>1e-9 or x[6][1]!=x[7][1]: print("  ",x[:6],x[6],x[7])
