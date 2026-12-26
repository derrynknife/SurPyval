# toml: conflicts that are only the old `read` list: ours, names carried into READ
import re, sys

p = re.compile(r"<<<<<<< [^\n]*\n(.*?)=======\n(.*?)>>>>>>> [^\n]*\n", re.S)
f = "surpyval/tests/conformance/proof_record.toml"
s = open(f).read()
names = []


def g(m):
    if "read = [" in m[2] and not m[1].strip():
        names.extend(re.findall(r'"(proofs/.*?: .*?)"', m[2]))
        return m[1]
    return m[0]


s = p.sub(g, s)
open(f, "w").write(s)
print("read list dropped:", len(names), "left", len(p.findall(s)))
