"""Refusals that say 'a whole stretch': is the best place strictly above everything around it?"""
import sys; sys.argv=['x']; exec(open('ua/run.py').read().split('if __name__')[0]); import glob,collections
bad=[];n=0
for d in (json.loads(s) for f in sorted(glob.glob('ua/r.*.jl')) for s in open(f)):
    if 'whole stretch' not in d.get('err',''): continue
    n+=1; kw,_=case(d['j']); u=d['unit']; R=rows(**kw); R=tuple(v/u if k<4 else v for k,v in enumerate(R)); 
    if not d.get('best'): continue
    v,a,b=d['best'][0]; e=d['edge']
    if e[1]<=e[0] and b-a<1e-3: continue   # (all agree with one age: narrow laws)
    a=e[0] if abs(a-e[0])<1e-7*(b-a) else a; b=e[1] if abs(b-e[1])<1e-7*(b-a) else b; 
    if not a<b: continue
    v=float(L(R,a,b)); w=b-a; hi=-1e99
    for q in (1e-3,1e-2,.1,.5):
        th=np.linspace(0,2*np.pi,181); A=a+q*w*np.cos(th); B=b+q*w*np.sin(th); A=np.minimum(A,e[0]); B=np.maximum(B,e[1]); ok=(np.abs(A-a)+np.abs(B-b)>1e-4*w)&(A<B); hi=max(hi,float(np.max(L(R,A[ok],B[ok]),initial=-1e99)))
    if hi<v-1e-9 and d['best'][0][0]<=v+1e-9: bad.append((d['j'],d['m'],d['kind'],d['win'],d['tie'],a,b,v,v-hi))
print(n,'refused as level; with one best place:',len(bad)); [print(q) for q in bad]

k=collections.Counter()
for d in (json.loads(s) for f in sorted(glob.glob('ua/r.*.jl')) for s in open(f)):
    t=d.get('err','')
    if 'highest towards' not in t or not d.get('best'): continue
    e=d['edge']; sp_=max(e[3]-e[2],1e-9); v,a,b=d['best'][0]
    near=[q for q in d['best'] if not(q[1]<e[2]-1e4*sp_ or q[2]>e[3]+1e4*sp_ or ('begins at' in t or 'begins ever' in t) and e[0]-q[1]<1e-5*(q[2]-q[1]) or ('ends at' in t or 'ends ever' in t) and q[2]-e[1]<1e-5*(q[2]-q[1]))]
    lim=[q for q in d['best'] if q not in near]; w='narrow' if 'narrower' in t else 'near' if 'begins at' in t or 'ends at' in t else 'at own end' if 'ever nearer' in t else 'wide'; k[w,'found' if 'was found' in t else 'shown']+=1
    if w!='narrow' and near and (not lim or near[0][0]>=lim[0][0]-1e-10): print('toward but law as high',d['j'],w,near[0],lim[:1],e,t[60:260])
print(k)
