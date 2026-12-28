exec(open("../lp2.py").read().split('print("no silent"')[0]); inf=np.inf
print("group only running, no window",f("E",x=[4,5,3,6],Z=[[0],[0],[1],[1]],c=[0,0,1,1],tr=[10,10,inf,inf]))
print("record just enough",f("E",x=[4,5,3,6],Z=[[0],[0],[1],[1]],tr=10)); print("just short",f("E",x=[4,5,9],Z=[[0],[0],[1]],c=[0,0,-1],tr=10))
k=dict(x=[2,8,8,3,4],Z=[[0],[0],[0],[1],[1]],tr=10); print("plain",f("E",**k)); print("w for early",f("E",w=[9,1,1,1,1],**k)); print("w for late",f("E",w=[.5,2,2,1,1],**k)); print("n for early",f("E",n=[9,1,1,1,1],**k))
