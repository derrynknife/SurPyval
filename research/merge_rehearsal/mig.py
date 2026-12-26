import re

f = "surpyval/tests/conformance/proof_record.toml"
s = open(f).read()
i = s.index("[[line]]")
head, rest = s[:i], s[i:]
out = []
for bl in re.split(r"(?=^\[\[)", rest, flags=re.M):
    old = re.findall(
        r"^proofs\.(existence|fit) = (\[.*?\])\n", bl, flags=re.M | re.S
    )
    cells = re.findall(r"^cells\.(\w+) = \{(.*?)\}", bl, flags=re.M | re.S)
    if old and cells:
        bl = re.sub(
            r"^proofs\.(existence|fit) = (\[.*?\])\n",
            "",
            bl,
            flags=re.M | re.S,
        )
        add = ""
        for w, c in cells:
            for k, v in re.findall(r'(\w+) = "(.*?)"', c):
                want = [
                    (a, p)
                    for a, p in old
                    if (a == "fit" and "proven" in v)
                    or (a == "existence" and "tested" in v)
                ]
                if want:
                    add += f"\n[line.proofs.{w}.{k}]\n" + "".join(
                        f"{a} = {p}\n" for a, p in want
                    )
        bl = bl.rstrip("\n") + "\n" + add + "\n"
        print("migrated", re.search("models = (.*)", bl)[1])
    out.append(bl)
open(f, "w").write(head + "".join(out))
