"""Run the code of a guide, block after block"""
import re,sys,warnings,io,contextlib; import matplotlib; matplotlib.use("Agg"); warnings.simplefilter("ignore")
t=open(sys.argv[1]).read().split("\n"); i=0; ns={}; n=bad=0; out=[]
while i<len(t):
    if t[i].startswith(".. jupyter-execute::"):
        i+=1; b=[]
        while i<len(t) and (not t[i].strip() or t[i].startswith("    ")): b.append(t[i][4:]); i+=1
        src="\n".join(l for l in b if not re.match(r":[\w-]+:",l)); n+=1; o=io.StringIO()
        try:
            with contextlib.redirect_stdout(o): exec(src,ns)
        except Exception as e:
            if ":raises:" not in "\n".join(b): bad+=1; print("BLOCK",n,type(e).__name__,str(e)[:200],src[:200])
        out.append(o.getvalue())
    else: i+=1
print(sys.argv[1],n,"blocks, failing",bad); print("\n".join(o for o in out if "Nelson" in o or "Kaplan" in o)[:1500])
