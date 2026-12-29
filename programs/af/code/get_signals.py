import re,os,sys,time,hashlib,urllib.request,json,concurrent.futures as C
DB,V,D=sys.argv[1:4]; B=f"https://physionet-open.s3.amazonaws.com/{DB}/{V}/"; os.makedirs(D,exist_ok=True); t=time.time()
def get(n,q=8):
    for i in range(q):
        try: return urllib.request.urlopen(B+n,timeout=60)
        except Exception as e: x=e; time.sleep(2+3*i)
    raise x
S={l.split(None,1)[1].strip():l.split()[0] for l in get("SHA256SUMS.txt").read().decode().split("\n") if l.strip()}
J=[n for n in S if n.rsplit(".",1)[-1] in("dat","hea","atr","qrs") and "/" not in n]
def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1<<22),b""): h.update(b)
    return h.hexdigest()
def one(n):
    o=f"{D}/{n}"
    if os.path.exists(o): return sha(o)==S[n]
    for i in range(6):
        try:
            r=get(n)
            with open(o+".part","wb") as f:
                for b in iter(lambda:r.read(1<<20),b""): f.write(b)
            if sha(o+".part")==S[n]: os.replace(o+".part",o); return True
        except Exception as e: time.sleep(3+3*i)
    print("not complete",n,flush=True); return False
with C.ThreadPoolExecutor(int(sys.argv[4])) as p: r=list(p.map(one,J))
print(DB,len(J),"files, checked by hash",sum(r),round(sum(os.path.getsize(f"{D}/{n}") for n in J if os.path.exists(f"{D}/{n}"))/1e9,2),"GB",round(time.time()-t),"s")
