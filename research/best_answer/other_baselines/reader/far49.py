import sys,json
src=open("../wt/lim.py").read().replace('range(260)','(49,145)'); src=src.replace("[:70] for v","[:900] for v"); sys.argv=["x","/dev/stdout"]; exec(src)
