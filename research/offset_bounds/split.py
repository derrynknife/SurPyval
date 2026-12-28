import json,collections,sys
T=collections.defaultdict(lambda:[0,0.,0.])
for l in open(sys.argv[1]):
    r=json.loads(l); q,t=r[-1]; k=r[6]
    if isinstance(t[0],str) or t[0][0]!=t[0][0]: g='no bound either way'
    elif k not in('param','sf','q'): g='hf, df, means'
    elif q[3]: g='asked and left'
    elif abs(q[1]-t[1])<.35*t[1] : g='refused at once ('+r[3]+')'
    else: g='shown'
    a=T[g]; a[0]+=1; a[1]+=q[1]; a[2]+=t[1]
for g,a in T.items(): print(g,a[0],'now',round(a[1],1),'today',round(a[2],1))
