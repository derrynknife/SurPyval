"""Change one sign or one constant in a script; the script must then not say "shown"."""
import re,subprocess,sys,os,shutil,itertools
P=sys.executable; SRC="/home/user/wt-gr/research/best_answer/gamma_running"
M=[ # file, old, new, script, args
("small_shapes.py","p = 1.0 + k.sq() * polygammas(k)[1]","p = 0.8 + k.sq() * polygammas(k)[1]","small_shapes.py"),
("small_shapes.py","m = k - q + h","m = k - q + 0.9 * h","small_shapes.py"),
("deep.py","THETA, ETA = 0.2, 0.5","THETA, ETA = 0.8, 0.5","deep.py"),
("deep.py","return (T + ETA * O.sq() - E).lo","return (T + 0.1 * ETA * O.sq() - E).lo","deep.py"),
("deep.py","    g = kap * q / phi\n    out = (3.0 * u * phi).lo > 1","    g = kap * q / phi\n    out = (1.0 * u * phi).lo > 1","deep.py"),
("small_shapes.py","    return (low - q / kh * w).lo","    return (low - 1.3*q / kh * w).lo","small_shapes.py"),
("small_shapes.py","br = a * (y.sq() - p1) + 2.0 * y * b + d","br = a * (y.sq() - p1) - 2.0 * y * b + d","small_shapes.py"),
("small_shapes.py","y = y - q.log()","y = y + q.log()","small_shapes.py"),
("small_shapes.py","p = 1.0 + k.sq() * polygammas(k)[1]","p = 0.97 + k.sq() * polygammas(k)[1]","small_shapes.py"),
("small_shapes.py","k * h * (1.0 + k * e).sq()","k * h * (1.05 + k * e).sq()","small_shapes.py"),
("small_shapes.py","m = k - q + h","m = k - q + 0.98 * h","small_shapes.py"),
("small_shapes.py","(k + 0.5) * (1.0 + m * v)","(k + 0.45) * (1.0 + m * v)","small_shapes.py"),
("deep.py","THETA, ETA = 0.2, 0.5","THETA, ETA = 0.45, 0.5","deep.py"),
("deep.py","c1 = -2 * ETA * l +","c1 = 2 * ETA * l +","deep.py"),
("deep.py","be = g * t - 1.0","be = g * t + 1.0","deep.py"),
("deep.py","be = g * t - 1.0","be = g * t - 0.8","deep.py"),
("deep.py","H = a * P2(x0 - x) * v / lx.sq()","H = 1.3 * a * P2(x0 - x) * v / lx.sq()","deep.py"),
("deep.py","O = -(1.0 - pi * ga)","O = -(1.0 - 3.0 * pi * ga)","deep.py"),
("deep.py","out = (3.0 * u * phi).lo > 1\n    out |= (x * phi * u).lo > E_MAX\n    g","out = (2.0 * u * phi).lo > 1\n    out |= (x * phi * u).lo > E_MAX\n    g","deep.py"),
("deep.py","g = kap * q / phi\n    out = (3.0 * u * phi).lo > 1","g = kap * q / phi\n    out = (2.0 * u * phi).lo > 1","deep.py"),
]
L=[("middle.py","A = S.sq() * (-d[\"Q\"] - e) - tw","A = S.sq() * (-d[\"Q\"] - e) + tw"),
("middle.py","- A_ * d[\"c1\"] + B_\n","- A_ * d[\"c1\"] - B_\n"),
("middle.py","(l.sq() - s) * L[0]","(l.sq() - 1.1 * s) * L[0]"),
("middle.py","T = d[\"M\"] * A + (S + d[\"c1\"]).sq()","T = d[\"M\"] * A + (S - d[\"c1\"]).sq()"),
("middle.py","THETA = 0.2","THETA = 0.6"),
("middle.py","b = a * sg * e1 / q","b = 0.8 * a * sg * e1 / q"),
("tables.py","trap = (r * g0 + g1) * (h / 2)","trap = (r * g0 + g1) * (h / 2.1)"),
("tables.py","return I(-m, m)","return I(-m, m)"),
("large_shapes.py","(-0.10, 0.05, 0.2553, 0.2280)","(-0.10, 0.05, 0.2153, 0.2280)"),
("large_shapes.py","(0.56, 0.60, 0.3849, 0.6320)","(0.56, 0.60, 0.3849, 0.5320)"),
("large_shapes.py","(-1.00, -0.60, 0.1171, 0.0563)","(-1.00, -0.60, -0.0171, 0.0563)"),
("large_shapes.py","v = 2.0 - (1.0 - 2.0 * r / Q).sq()","v = 2.4 - (1.0 - 2.0 * r / Q).sq()"),
("ball.py","top = 0.5 + e2 / 12.0","top = 0.52 + e2 / 12.0"),
("large_shapes.py","c1 = M * lin - 2.0 * d[\"c1\"]","c1 = -M * lin - 2.0 * d[\"c1\"]"),
]
def run(i):
    big=i>=len(M); m=(L[i-len(M)]+("one.py",)) if big else M[i]
    d=f"m{i}"; shutil.rmtree(d,ignore_errors=True); os.makedirs(d)
    for f in ("ball","tables","middle","small_shapes","deep","large_shapes"): shutil.copy(f"{SRC}/{f}.py",d)
    s=open(f"{d}/{m[0]}").read(); n=s.count(m[1])
    if n==0: return i,"TEXT NOT FOUND",m[1]
    open(f"{d}/{m[0]}","w").write(s.replace(m[1],m[2],1))
    open(f"{d}/one.py","w").write("import large_shapes as L\nfor j in ((0,10),(690,700),(1290,1300)):\n    r=L.chunk(j); assert min(v for k,v in r.items() if k!='boxes')>0,'NOT SHOWN '+str(min((v,k) for k,v in r.items() if k!='boxes'))\nprint('shown')\n")
    try: r=subprocess.run([P,m[3]],cwd=d,capture_output=True,text=True,timeout=900); o=(r.stdout+r.stderr).strip().splitlines()[-1:]
    except subprocess.TimeoutExpired: o="time out"
    return i,m[2][:70],o
if __name__=="__main__":
    from multiprocessing.pool import ThreadPool
    a,b=int(sys.argv[1]),int(sys.argv[2]); 
    for r in ThreadPool(4).imap(run,range(a,min(b,len(M)+len(L)))): print(*r,flush=True)
