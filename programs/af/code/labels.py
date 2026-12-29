import numpy as np,os,re,glob,csv
R="STUDY/af/labels/"; CODE={v:k for k,v in dict(NOTQRS=0,N=1,L=2,R=3,a=4,V=5,F=6,J=7,A=8,S=9,E=10,j=11,P=12,Q=13).items()}; BEAT=set(range(1,14))|{25,30,34,35,38,41}
def ann(p):
    d=np.frombuffer(open(p,"rb").read(),"<u2").astype(int); i=t=0; T=[]; C=[]; X=[]
    while i<len(d):
        a,v=d[i]>>10,d[i]&1023; i+=1
        if a==0 and v==0: break
        if a==59: k=(d[i]<<16)+d[i+1]; t+=k-(1<<32) if k>=1<<31 else k; i+=2
        elif a in(60,61,62): pass
        elif a==63: X[-1]=d[i:i+(v+1)//2].astype("<u2").tobytes()[:v].decode("latin1").strip("\0 "); i+=(v+1)//2
        else: t+=v; T.append(t); C.append(a); X.append("")
    return np.array(T),np.array(C),X
def hea(p):
    l=open(p).read().split("\n")[0].split(); return float(l[2].split("/")[0]),int(l[3]) if len(l)>3 else None
def rhythm(p,h):
    f,n=hea(h); T,C,X=ann(p); n=n or T[-1]; q=[(t/f,x.strip("(")) for t,x in zip(T,X) if x.startswith("(")]; return [(a,b[0],x) for (a,x),b in zip(q,q[1:]+[(n/f,"")])],n/f
def merge(E,gap=0):
    o=[]
    for a,b in sorted(E):
        if o and a<=o[-1][1]+gap+1e-6: o[-1][1]=max(b,o[-1][1])
        else: o.append([a,b])
    return o
def load(db):
    out=[]
    if db=="iridia":
        M={r["record_id"]:r for r in csv.DictReader(open(R+"iridia_metadata.csv"))}
        for k,m in M.items():
            p=f"{R}iridia/{k}_ecg_labels.csv"
            if not os.path.exists(p): continue
            S=[r for r in csv.DictReader(open(p))]; E=[(int(r["start_file_index"])*0+0,r) for r in S]; out.append((k,m["patient_id"],int(m["record_seconds"]),S))
        return out
    for a in sorted(glob.glob(f"{R}{db}/*.atr")): k=os.path.basename(a)[:-4]; q,h=rhythm(a,a[:-3]+"hea"); out.append((k,k,h,q))
    return out
if __name__=="__main__":
    from collections import Counter
    for db in("afdb","ltafdb","shdb-af"):
        L=load(db); c=Counter(); s=Counter()
        for k,p,h,q in L:
            for a,b,x in q: c[x]+=1; s[x]+=b-a
        print(db,len(L),"hours",round(sum(x[2] for x in L)/3600),"intervals",dict(c),"hours by rhythm",{k:round(v/3600,1) for k,v in s.items()})
        for fl in(0,1):
            for m in(0,30,60):
                n=[];d=[];sh=[]
                for k,p,h,q in L: e=[(a,b) for a,b in merge([(a,b) for a,b,x in q if x=="AFIB" or fl and x=="AFL"]) if b-a>=m]; n.append(len(e)); d+=[b-a for a,b in e]; sh.append(sum(b-a for a,b in e)/h)
                n=np.array(n);sh=np.array(sh); print("  flutter" if fl else "  no flutter","min",m,"s: episodes",n.sum(),"recordings with",(n>0).sum(),"without",(n==0).sum(),"one all day (>95%)",(sh>.95).sum(),"median per recording",np.median(n[n>0]),"quartiles",np.percentile(n[n>0],[25,75]),"max",n.max(),"top five hold %.0f%%"%(100*np.sort(n)[-5:].sum()/n.sum()),"median length min",round(np.median(d)/60,1))
