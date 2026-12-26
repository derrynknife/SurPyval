import re
p=re.compile(r"<<<<<<< [^\n]*\n(.*?)=======\n(.*?)>>>>>>> [^\n]*\n",re.S)
f="surpyval/utils/maximum_check.py"; s=open(f).read()
def g(m):
    if m[1].startswith("        \"") and m[2].startswith("        \""): return m[1]+"    ),\n    ProofEntry(\n"+m[2]
    return m[0]
s=p.sub(g,s); open(f,"w").write(s); print("mc left",len(p.findall(s)))
