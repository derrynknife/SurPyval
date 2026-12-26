import sys,pickle;
from trial import *
from collections import Counter
C=Counter();H=Counter();worst=[]
for s in sys.argv[1:]:
    for a,b in zip(pickle.load(open(f"b{s}","rb")),pickle.load(open(f"n{s}","rb"))):
        sc,k,nm,rows,oa,wa,_=a;ob,wb,_=b[4:];C[oa[0],ob[0]]+=1
        fa,fb=type(oa[1]) is list,type(ob[1]) is list
        if fa and fb:
            g=float(ll(nm,ob[1],rows)-ll(nm,oa[1],rows))
            H["better>1e-6" if g>1e-6 else "same" if g>-1e-6 else "worse>1e-6"]+=1
            if g<-1e-6: worst.append((g,s,k,sc,nm,oa[0],ob[0]))
            if (wb>0)>(wa>0): print("NEW WARNING",s,k,sc,nm,oa[0],ob[0],"ll change",g)
        elif fa!=fb: H["now refused" if fa else "refused->fit "+ob[0]]+=1
print(C);print(H)
for x in sorted(worst)[:25]:print(x)
