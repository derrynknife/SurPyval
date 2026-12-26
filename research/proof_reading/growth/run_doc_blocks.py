import re,sys,textwrap,warnings,traceback
warnings.simplefilter("ignore");import matplotlib;matplotlib.use("Agg")
f=sys.argv[1];L=open(f).read().split("\n");ns={};i=0;bad=0
while i<len(L):
    if L[i].startswith(".. jupyter-execute::"):
        at=i+1;i+=1
        while i<len(L) and (L[i].strip().startswith(":") or not L[i].strip()): i+=1
        b=[]
        while i<len(L) and (L[i].startswith("    ") or not L[i].strip()): b.append(L[i]);i+=1
        try: exec(compile(textwrap.dedent("\n".join(b)),f"{f}:{at}","exec"),ns)
        except Exception as e:
            bad+=1;tb=traceback.extract_tb(e.__traceback__);print(f.split("/")[-1],"block at line",at,type(e).__name__,str(e)[:150],"| line in block",tb[1].lineno if len(tb)>1 else "")
    else: i+=1
print(f.split("/")[-1],"failed blocks:",bad)
