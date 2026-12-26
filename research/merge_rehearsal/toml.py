# toml: conflicts that are only the old `read` list: ours, names carried into READ
import re,sys
p=re.compile(r"<<<<<<< [^\n]*\n(.*?)=======\n(.*?)>>>>>>> [^\n]*\n",re.S)
f="surpyval/tests/conformance/proof_record.toml"; s=open(f).read(); names=[]
def g(m):
    if "read = [" in m[2] and not m[1].strip():
        names.extend(re.findall(r'"(proofs/.*?: .*?)"',m[2])); return m[1]
    return m[0]
s=p.sub(g,s); open(f,"w").write(s)
names=[n for n in names if "limited_share" not in n]
g2="surpyval/utils/theorems.py"; t=open(g2).read(); by={}
for n in names: by.setdefault(n.split(": ")[0],[]).append(n.split(": ")[1])
import json
i=t.index("    }\n)")
add="".join("        *(\n            f\"%s: {k}\"\n            for k in (%s,)\n        ),\n"%(pg,", ".join(json.dumps(x) for x in v)) for pg,v in by.items())
open(g2,"w").write(t[:i]+add+t[i:]); print("carried",{k:len(v) for k,v in by.items()}, "left",len(p.findall(s)))
