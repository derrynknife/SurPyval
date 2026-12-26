import re, sys

p = re.compile(r"<<<<<<< [^\n]*\n(.*?)=======\n(.*?)>>>>>>> [^\n]*\n", re.S)
for f in sys.argv[1:]:
    s = open(f).read()
    for m in p.finditer(s):
        print("@@@", f, s[: m.start()].count("\n") + 1)
        print("O:\n" + "\n".join(l[:210] for l in m[1].split("\n")[:60]))
        print("T:\n" + "\n".join(l[:210] for l in m[2].split("\n")[:60]))
