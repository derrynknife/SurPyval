"""Kinds offered and never swept, by (class, method, kind) and by (class, kind)."""
import collections,surpyval.tests.conformance.test_options as o
swept=set(); swept2=set()
for c in o.CASES:
    for s in c.bounds: swept.add((c.model_class,s.method,s.kwargs.get("method") or "wald")); swept2.add((c.model_class,s.kwargs.get("method")))
off=collections.defaultdict(list)
for q in o._method_probe_params():
    c,n=q.values
    for k in o.also_offered(c,n): off[c.model_class,n,k].append(c.name)
done={(p.values[0].model_class,p.values[1],p.values[2]) for p in o._never_swept_params()}
lost=sorted(k for k in off if k not in swept and k not in done); print("offered",len(off),"swept somewhere in class&method",sum(k in swept for k in off),"real now",len(done),"worked out by neither",len(lost)); print(collections.Counter(k[2] for k in lost)); print(collections.Counter(k[1] for k in lost).most_common(12))
g=collections.defaultdict(list); [g[a.rsplit(".",1)[1],k].append(m) for a,m,k in lost]; [print(*z) for z in sorted(g.items())]
