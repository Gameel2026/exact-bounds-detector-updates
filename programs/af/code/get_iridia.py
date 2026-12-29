import os,sys,time,json,hashlib,urllib.request,concurrent.futures as C
O=sys.argv[1]; os.makedirs(O,exist_ok=True); t=time.time(); f=[x for x in json.load(urllib.request.urlopen("https://zenodo.org/api/records/8405941",timeout=60))["files"] if x["key"].endswith("v1.0.1.zip")][0]; U=f["links"]["self"]; N=f["size"]; Z=O+"/"+f["key"]; K=64<<20; print(f["key"],N,f["checksum"],flush=True)
P=[(a,min(N,a+K)) for a in range(0,N,K)]
def one(q):
    a,b=q; o=f"{O}/{a:012d}.piece"
    if os.path.exists(o) and os.path.getsize(o)==b-a: return
    for i in range(40):
        try:
            r=urllib.request.urlopen(urllib.request.Request(U,headers={"Range":f"bytes={a}-{b-1}"}),timeout=60); n=0
            with open(o+".tmp","wb") as g:
                for d in iter(lambda:r.read(1<<20),b""): g.write(d); n+=len(d)
            if n==b-a: os.replace(o+".tmp",o); return
        except Exception as e: time.sleep(min(60,5+5*i))
    print("not complete",a,flush=True)
with C.ThreadPoolExecutor(4) as p: list(p.map(one,P))
h=hashlib.md5()
with open(Z,"wb") as g:
    for a,b in P: d=open(f"{O}/{a:012d}.piece","rb").read(); g.write(d); h.update(d)
ok="md5:"+h.hexdigest()==f["checksum"]; print("hash equal",ok,round(time.time()-t),"s")
if ok: [os.remove(f"{O}/{a:012d}.piece") for a,b in P]
