import ast,pathlib,random,re
page=open("docs/proofs/rows.rst").read(); page=page[page.index("rows-of-their-own"):]
R=pathlib.Path("surpyval"); found={}
def isc(n): 
    return (isinstance(n,ast.Name) and n.id in("c","codes","cens")) or (isinstance(n,ast.Attribute) and n.attr=="c") or (isinstance(n,ast.Subscript) and isc(n.value))
for f in R.rglob("*.py"):
    if "tests" in f.parts: continue
    t=ast.parse(f.read_text())
    def walk(n,q):
        for m in ast.iter_child_nodes(n):
            if isinstance(m,(ast.FunctionDef,ast.ClassDef)): walk(m,q+[m.name])
            else:
                if isinstance(m,ast.Compare) and isc(m.left): found.setdefault((str(f.relative_to(R)),".".join(q)),0)
                walk(m,q)
    walk(t,[])
print(len(found))
skip=("diagnostics","metrics")
rest=[k for k in sorted(found) if not k[0].startswith(skip) and not any(re.search(r"\b"+p+r"\b",page) for p in k[1].split(".") if p) and pathlib.Path(k[0]).stem not in("data_formats","surpyval_data")]
print("not named on the page",len(rest)); random.seed(20261227); five=random.sample(rest,5); print("FIVE",five)
for k in rest: print(k)
# names on the page that do not exist
names=set(re.findall(r"``([\w./]+)``",page))
src="\n".join(f.read_text() for f in R.rglob("*.py") if "tests" not in f.parts)
for n in sorted(names):
    last=n.split(".")[-1] if not n.endswith((".py","/")) else None
    if last and not re.search(r"(def|class) "+last+r"\b",src): print("NO SUCH NAME",n)
    if n.endswith((".py","/")) and not (R/n).exists() and not list(R.rglob(n.strip("/"))): print("NO SUCH FILE",n)
