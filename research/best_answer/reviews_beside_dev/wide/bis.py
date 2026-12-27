import subprocess,ast
G=["git","-C","/home/user/wt-bi"]; L=subprocess.check_output(G+["log","--first-parent","--format=%h","--reverse","03096e075..448d7928f"],text=True).split(); L=["03096e075"]+L; print(len(L)); memo={}
def probe(i):
    if i in memo: return memo[i]
    subprocess.check_call(G+["checkout","-q",L[i]])
    import os; o=subprocess.run(["../v3.12/bin/python","three.py"],env={**os.environ,"PYTHONPATH":"/home/user/wt-bi","PYTHONDONTWRITEBYTECODE":"1"},capture_output=True,text=True); s=o.stdout.strip()
    parts=s.replace("| lfp","|").replace("| NB","|").replace("|","").replace(") (",")@(").split("@"); r=[p.strip() for p in parts]; r=[q for p in r for q in p.replace(")  (",")@(").split("@")]; memo[i]=r; return r
a,b=probe(0),probe(len(L)-1); print(a,b,sep="\n",flush=True)
names=["cure LogNormal","cure Gamma","cure LogLogistic","lfp left some","lfp none","NB PH"]
for j,n in enumerate(names):
    lo,hi=0,len(L)-1
    while hi-lo>1:
        m=(lo+hi)//2; r=probe(m)
        if len(r)>j and r[j]==a[j]: lo=m
        else: hi=m
    print(n,"changes at",subprocess.check_output(G+["log","-1","--format=%h %s",L[hi]],text=True).strip(),probe(lo)[j] if len(probe(lo))>j else probe(lo),"->",probe(hi)[j] if len(probe(hi))>j else probe(hi),flush=True)
