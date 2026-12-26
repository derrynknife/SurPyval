import sys; src=open("fit.py").read().replace('(open("data.pkl", "rb"))[which]:','(open("data.pkl", "rb"))[which][int(sys.argv[4]):int(sys.argv[5])]:'); exec(src)
