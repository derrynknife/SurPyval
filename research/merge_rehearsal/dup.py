import tomllib, re

f = "surpyval/tests/conformance/proof_record.toml"
s = open(f).read()
# blocks with a key or a proofs table twice
for m in re.finditer(r"^\[\[(row|line)\]\]\n.*?(?=^\[\[|\Z)", s, re.S | re.M):
    b = m[0]
    heads = re.findall(r"^\[(?!\[)(.+?)\]", b, re.M)
    keys = re.findall(
        r"^(\w[\w.]*) = ", b.split("\n[row.")[0].split("\n[line.")[0], re.M
    )
    d = [x for x in set(heads) if heads.count(x) > 1] + [
        x for x in set(keys) if keys.count(x) > 1
    ]
    if d:
        print("line", s[: m.start()].count("\n") + 1, d)
        print(b)
