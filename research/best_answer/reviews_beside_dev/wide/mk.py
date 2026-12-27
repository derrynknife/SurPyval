exec(open("widec.py").read().split("m=int(")[0])
b=set(sum((S[w] for w in S if w not in("same","level","refused by both","now fitted","higher","MPS higher","level, label not proven -> verified","too long: dev True, now True")),[])); json.dump(sorted(b,key=str),open("only.json","w")); print(len(b))
