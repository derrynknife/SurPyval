"""The guide's code blocks about frailty, on this tree; printed values and time."""
import re,sys,time,io,contextlib,warnings,json
import matplotlib; matplotlib.use("Agg")
root=sys.argv[1]; pat=re.compile(sys.argv[2],re.S); out={}
for doc in sys.argv[3:]:
    s=open(f"{root}/docs/{doc}").read(); ns={}
    lines=s.split("\n"); blocks=[]; a=0
    while a<len(lines):
        if re.match(r"\.\. (code|jupyter-execute|code-block|testcode)::",lines[a]) and "bash" not in lines[a] and "json" not in lines[a]:
            b=a+1; body=[]
            while b<len(lines) and (not lines[b].strip() or lines[b][0]==" "): body.append(lines[b]); b+=1
            blocks.append(__import__("textwrap").dedent("\n".join(l for l in body if not re.match(r"^\s+:[a-z-]+:",l)))); a=b
        else: a+=1
    for i,b in enumerate(blocks):
        code=b
        if not pat.search(code) and i>40**9: continue
        buf=io.StringIO(); t=time.time()
        with warnings.catch_warnings(record=True) as w, contextlib.redirect_stdout(buf):
            warnings.simplefilter("always")
            try: exec(code,ns); e=""
            except BaseException as ex: e=type(ex).__name__+str(ex)[:150]
        if pat.search(code): out[f"{doc}#{i}"]=(buf.getvalue(),e,[str(q.message)[:150] for q in w],round(time.time()-t,2),code[:160])
print("RAN",len(out),"ERR",[(k,v[1],v[4]) for k,v in out.items() if v[1]])
