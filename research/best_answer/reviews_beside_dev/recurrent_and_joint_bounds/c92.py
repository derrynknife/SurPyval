import json,glob,numpy as np
D=[json.loads(s) for f in glob.glob('rb/t92_*.jl') for s in open(f)]; W=[];n=0;L=[]
for d in D:
    if 'z' not in d: continue
    lo,up=d['true']; z=d['z']; zc=d['zc']
    # the function may be read as sf: then the ends are of -z
    c=[]
    for sg in (1,-1):
        zz=sorted(sg*v for v in z); T=(lo,up)
        if d['bd']=='two-sided': e=[zz[0]-lo,up-zz[1]]
        else: e=min(([zz[0]-lo],[up-zz[0]]),key=lambda q:abs(q[0]))
        c.append(e)
    e=min(c,key=lambda q:np.nansum(np.abs([v if np.isfinite(v) else 0 for v in q])))
    for v in e:
        if np.isfinite(v): n+=1; W.append((v,d['k'],d['path'],d['bd'],z,(lo,up)))
W.sort(key=lambda q:q[0]); print(len(D),'calls',n,'ends; short by >1e-8:',sum(w[0]>1e-8 for w in W),'mine short by >1e-8:',sum(w[0]<-1e-8 for w in W)); [print(w) for w in W[-6:]]; [print(w) for w in W[:5]]; print('slowest',max(d.get('t',0) for d in D),'sum',sum(d.get('t',0) for d in D))
