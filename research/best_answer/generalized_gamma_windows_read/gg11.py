import pickle,glob
A,B={},{}
for f in glob.glob("../gg1n_gg_*.pkl"): A.update(pickle.load(open(f,"rb")))
for f in glob.glob("../gg1n_ggb_*.pkl"): B.update(pickle.load(open(f,"rb")))
O={}
for f in glob.glob("../gg1_gg_*.pkl"): O.update(pickle.load(open(f,"rb")))
for s in A:
    if s in B and (B[s][0][0],A[s][0][0]) in(("not proven","no finite maximum"),("no finite maximum","local maximum"),("no finite maximum","not proven")): print(s,"base",B[s][0],"new",A[s][0],A[s][2][:1] and A[s][2][0][:300])
