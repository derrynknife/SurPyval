import json,sys,collections,numpy as np
C=collections.Counter(); n=ok=0; ta=tb=0; tl=[0,0]
for f in sys.argv[1:]:
  for l in open(f):
    k,name,nn,rows,run,al,what,at,mx,phi,(a,b)=json.loads(l); n+=1; ta+=a[1]; tb+=b[1]
    why=a[3]
    if why: C[(what,why[0])]+=1; tl[0]+=a[1]; tl[1]+=b[1]
    elif what in('param','sf','q'): ok+=1
    va,vb=a[0],b[0]
    if isinstance(va,str) or isinstance(vb,str):
        if va!=vb: print('STR',k,name,what,at,va,vb,why)
        continue
    if what=='param': i={'gamma':0}.get(at)
    for x,y in zip(va,vb):
        d=0 if x==y or x!=x and y!=y else abs(x-y)/max(abs(vb[1]-vb[0]),1e-300) if np.isfinite(x-y) else 9
        if d>1e-6: print('MOVED %.1e'%d,k,name,nn,rows,al,what,at,va,vb,why)
        elif why and x!=y and x==x: print('left, not to the bit',k,what,at)
    if a[2]!=b[2]: print('WARN',k,name,what,at,va,vb,a[2],'| today',b[2],why)
print(n,'questions',ok,'shown; s',round(ta),round(tb),'left:',[round(x) for x in tl]); print(*C.most_common(),sep='\n')
