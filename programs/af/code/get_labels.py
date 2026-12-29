import urllib.request,re,os,concurrent.futures as C,time
B="https://physionet-open.s3.amazonaws.com/"
def g(u):
    for q in range(5):
        try: return urllib.request.urlopen(urllib.request.Request(u,headers={"User-Agent":"python"}),timeout=60).read()
        except Exception as e: err=e; time.sleep(1+q)
    raise err
J=[]
for db,v,ext in (("shdb-af","1.0.1",("atr","hea","qrs","csv","txt","md")),("ltafdb","1.0.0",("atr","hea","qrs","html","md")),("afdb","1.0.0",("atr","hea","qrs","qrsc","txt"))):
    s=g(f"https://physionet.org/files/{db}/{v}/").decode(); os.makedirs(f"labels/{db}",exist_ok=True)
    J+=[(f"{B}{db}/{v}/{n}",f"labels/{db}/{n}") for n in re.findall(r'<a href="([^"/]+)">',s) if n.rsplit(".",1)[-1] in ext]
def one(j):
    if not os.path.exists(j[1]): open(j[1],"wb").write(g(j[0]))
t=time.time()
with C.ThreadPoolExecutor(16) as p: list(p.map(one,J))
print(len(J),round(time.time()-t),"s")
