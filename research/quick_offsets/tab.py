import json,sys,numpy as np,collections
L=lambda fs:{q[0]:q for f in fs for q in map(json.loads,open(f))}
A=L(['t.A','t.B']); B=L(sys.argv[1:]); fam=lambda k:{'M':'mixtures','P':'promotion time','T':'offsets, late entry'}.get(k[0]) or ('offsets' if 'O' in k and k!='WOL' else 'offset and share' if k=='WOL' else 'share, zeros')
T=collections.defaultdict(lambda:[0]*8)
for i in sorted(B):
    a,b=A[i],B[i]; t=T[fam(a[1])]; t[0]+=1; t[4]+=a[7]; t[5]+=b[7]; t[6]+=a[8]; t[7]+=b[8]; q=b[11] if len(b)>11 else []; used=sum(x=='used' for x in q); no=[x[1] for x in q if x!='used']; back=bool(no)
    va,vb=a[6],b[6]; t[1]+=not back and used>0; t[2]+=back
    if isinstance(va,str) or isinstance(vb,str): 
        if va!=vb: print(i,a[1:6],va,vb)
        continue
    d=[abs(x-y)/max(abs(x-a[10]),1e-300) if np.isfinite(x) and np.isfinite(y) else 0 if x==y else 9 for x,y in zip(va,vb)]
    if max(d)>1e-6: t[3]+=1; print('MOVED',i,a[1:6],va,vb,'%.1e'%max(d))
    if back and va!=vb: print('sent back and not to the bit',i,va,vb)
    if a[9]!=b[9]: print('WARNINGS',i,a[9],b[9])
    if '-v' in sys.argv or len(sys.argv)>9: pass
print('%-20s'%'','cases quick back moved | s today, now | calls today, now')
for k,t in T.items(): print('%-20s'%k,*t[:4],'|',round(t[4],1),round(t[5],1),'|',t[6],t[7])
C=collections.Counter(x[1] for b in B.values() for x in (b[11] if len(b)>11 else []) if x!='used'); print(*C.most_common(),sep='\n')
