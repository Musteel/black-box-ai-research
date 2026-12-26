# %% prepare
from pathlib import Path
from itertools import product,combinations
import io, json, sys, tempfile, zipfile
import numpy as np
import pandas as pd
import torch
from torch import nn
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

P,SEEDS=17,(0,1,2)
KEYS=(1716,1717)
D,HEADS,FF,DROP=48,4,128,0.25
STEPS,LR,WD=6000,.003,1.0
TOL=1e-4
CACHE=Path("Phase_13_Experiment.zip")  # Optional. Set to None to train everything.
base_dir=Path("phase_13_runs")
base_dir.mkdir(exist_ok=True)
folder=Path(tempfile.mkdtemp(dir=base_dir,prefix="omissions_"))
print("Python",sys.version.split()[0],"· PyTorch",torch.__version__,"· NumPy",np.__version__)
print("Output",folder.name)

# %% split
def split_pairs(p, seed):
    pairs = list(product(range(p),repeat=2))
    held = set()
    rng = np.random.default_rng(seed)
    for c in range(p):
        eligible = [(a,b) for a,b in pairs if a<b and (a+b)%p==c]
        for j in rng.choice(len(eligible), size=2, replace=False):
            a,b = eligible[j]
            held.update([(a,b),(b,a)])
    x = torch.tensor(pairs,dtype=torch.long)
    y = (x[:,0]+x[:,1]) % p
    test = torch.tensor([pair in held for pair in pairs])
    return x,y,~test,test

def manifest(key):
    x,y,tr,te=split_pairs(P,key)
    a,b=x.T
    assert (torch.bincount(y[te])==4).all() and (torch.bincount(y[tr])==13).all()
    assert not (te & (a==b)).any()
    assert torch.equal(te.view(P,P),te.view(P,P).T)
    return pd.DataFrame(dict(split_seed=key,a=a.numpy(),b=b.numpy(),truth=y.numpy(),
                             split=np.where(te.numpy(),"test","train")))

splits=pd.concat([manifest(key) for key in KEYS],ignore_index=True)
print(pd.crosstab(splits.split_seed,splits.split))
# %% architecture
class TinyTransformer(nn.Module):
    def __init__(self,kind):
        super().__init__()
        assert kind=='relu'
        self.emb = nn.Embedding(P+1,D)
        self.qkv = nn.Linear(D,3*D,bias=False)
        self.mix = nn.Linear(D,D,bias=False)
        self.mlp = nn.Sequential(nn.Linear(D,FF,bias=False),
                                 nn.ReLU(),
                                 nn.Dropout(DROP),nn.Linear(FF,D,bias=False))
        self.read = nn.Linear(D,P,bias=False)
        nn.init.normal_(self.emb.weight,std=.1)

    def forward(self,pairs,E=None):
        # For a single block only the last token's query affects the prediction.
        E = self.emb.weight if E is None else E
        dk = D//HEADS
        q,k,v = self.qkv(E).view(-1,3,HEADS,dk).unbind(1)
        ids = torch.cat((pairs,torch.full_like(pairs[:,:1],P)),dim=1)
        scores = (k*q[-1]).sum(-1)/dk**.5
        att = scores[ids].softmax(1)
        pooled = (att.unsqueeze(-1)*v[ids]).sum(1).reshape(-1,D)
        h = E[-1]+self.mix(pooled)
        return self.read(h+self.mlp(h))

def metrics(z,mask,y):
    use = z[mask].double()
    truth = y[mask]
    correct = int((use.argmax(1)==truth).sum())
    return dict(correct=correct,acc=correct/len(truth),
                loss=nn.functional.cross_entropy(use,truth).item())

# %% train
def fit(key,seed,dest,kind):
    X,y,train,test=split_pairs(P,key)
    torch.manual_seed(seed)
    model = TinyTransformer(kind)
    opt = torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=WD,betas=(.9,.98))
    tr_x,tr_y = X[train],y[train]
    log = []
    for step in range(STEPS+1):
        if step%100==0 or step in (10,25,50):
            model.eval()
            with torch.no_grad():
                scores = model(X)
                left,right = metrics(scores,train,y),metrics(scores,test,y)
                log.append(dict(seed=seed,step=step,train_acc=left["acc"],test_acc=right["acc"],
                                train_loss=left["loss"],test_loss=right["loss"]))
        if step==STEPS:
            break
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(tr_x).double(),tr_y)
        loss.backward()
        opt.step()
    model.eval()
    torch.save(model.state_dict(),dest/f"seed_{seed}.pt")
    return model,log


# %% load
def load_or_train(kind,cache):
    bank={}
    used=cache is not None and Path(cache).is_file()
    print(kind,"· saved weights" if used else "· training")
    for key in KEYS:
        dest=folder/kind/f"split_{key}"
        dest.mkdir(parents=True,exist_ok=True)
        records=[]
        for seed in SEEDS:
            if used:
                loc=f"{kind}/split_{key}/"
                with zipfile.ZipFile(cache) as z:
                    state=torch.load(io.BytesIO(z.read(loc+f"seed_{seed}.pt")),map_location="cpu",weights_only=True)
                    logs=pd.read_csv(io.BytesIO(z.read(loc+"training_history.csv")))
                m=TinyTransformer(kind)
                m.load_state_dict(state)
                m.eval()
                torch.save(m.state_dict(),dest/f"seed_{seed}.pt")
                trace=logs.loc[logs.seed==seed].to_dict("records")
            else:
                m,trace=fit(key,seed,dest,kind)
            x,y,tr,te=split_pairs(P,key)
            with torch.no_grad():
                logits=m(x)
                left=metrics(logits,tr,y)["acc"]
                right=metrics(logits,te,y)["acc"]
            assert np.isclose(trace[-1]["test_acc"],right)
            print(f"{key} · seed {seed} · train {left:.1%} · test {right:.1%}",flush=True)
            bank[kind,key,seed]=m
            records.extend(trace)
        pd.DataFrame(records).to_csv(dest/"training_history.csv",index=False)
    return bank

bank={}
for kind in ("relu",):
    bank.update(load_or_train(kind,CACHE))

# %% editing
def waves(E):
    F=torch.fft.rfft(E,dim=0,norm="ortho")
    parts={}
    for k in range(1,9):
        band=torch.zeros_like(F)
        band[k]=F[k]
        parts[k]=torch.fft.irfft(band,dim=0,n=P,norm="ortho")
    torch.testing.assert_close(sum(parts.values())+E.mean(0),E,atol=1e-10,rtol=0)
    power={k:float(v.square().sum()) for k,v in parts.items()}
    chosen=tuple(sorted(sorted(power,key=power.get,reverse=True)[:2]))
    return parts,chosen

def change(parts,pair,a,d):
    return sum(parts[k][(a+d)%P]-parts[k][a] for k in pair)

def attention(m,left,right):
    eq=m.emb.weight[-1].expand(len(left),-1)
    q,k,v=m.qkv(torch.stack([left,right,eq],1)).reshape(len(left),3,3,HEADS,D//HEADS).unbind(2)
    att=((q[:,2:]*k).sum(-1)/(D//HEADS)**0.5).softmax(1)
    return (att[...,None]*v).sum(1)

def read_heads(m,heads):
    h=m.emb.weight[-1]+m.mix(heads.flatten(1))
    z=m.read(h+m.mlp(h))
    return z-z.mean(1,keepdim=True)

H=tuple(range(HEADS))
PAIRS=list(combinations(H,2))
GROUPS=[g for n in range(5) for g in combinations(H,n)]
def label(g):
    return "+".join("H"+str(i) for i in g) or "Original"

binary=torch.tensor([[int(i in g) for i in H] for g in GROUPS],dtype=torch.float64)
targets=binary[11:]

# %% probes
def pair_rule(y,mat):
    # y contains exactly the original, four singles and six pairs on this input.
    assert y.shape[0]==11
    z0=y[0]
    single=y[1:5]-z0
    cross=torch.stack([y[5+p]-y[1+i]-y[1+j]+z0 for p,(i,j) in enumerate(PAIRS)])
    ij=torch.stack([mat[:,i]*mat[:,j] for i,j in PAIRS],1)
    return z0[None]+torch.einsum("mh,hnc->mnc",mat,single)+torch.einsum("mp,pnc->mnc",ij,cross)

def inputs(m,x,parts,top):
    a,b=x.T
    E=m.emb.weight[:P]
    old=attention(m,E[a],E[b])
    new=attention(m,E[a]+change(parts,top,a,1),E[b])
    return old,new

def forward_replays(m,old,new,mat):
    z=[]
    for a in mat:
        mix=old+(new-old)*a[None,:,None]
        z.append(read_heads(m,mix))
    return torch.stack(z)


# %% bounds
CAP=64
TOLS=(0.1,0.01,0.0001)
PAD=1e-9

def geometry(m,old,new):
    # u0 and step give hidden inputs before ReLU. B maps a unit to 17 centered logits.
    R=m.read.weight-m.read.weight.mean(0,keepdim=True)
    U=m.mlp[0].weight
    B=R @ m.mlp[-1].weight
    M=m.mix.weight.reshape(D,HEADS,D//HEADS)
    dh=torch.einsum("nhp,dhp->nhd",new-old,M)
    u0=(m.emb.weight[-1]+m.mix(old.flatten(1))) @ U.T
    sign=torch.where(u0>0,-1.,1.).double()
    return sign*u0, (dh @ U.T)*sign[:,None,:], B

def hinge(base,step,masks):
    return torch.relu(base[None]+torch.einsum('sh,nhj->snj',masks,step))

def prepare(m,x):
    parts,top=waves(m.emb.weight[:P])
    old,new=inputs(m,x,parts,top)
    base,step,B=geometry(m,old,new)
    probes=forward_replays(m,old,new,binary[:11])
    pair=pair_rule(probes,targets)
    p=pair_rule(hinge(base,step,binary[:11]),targets)
    upper=hinge(base,step.clamp_min(0),targets)
    lo,hi=-p,upper-p
    return old,new,top,probes[0],(base,step,B,p,lo,hi,pair)

# %% ranking
PRIMARY=('filtered','magnitude','shuffle')
SHUFFLES={('shuffle' if i==0 else f'shuffle{i+1}'):1300+i for i in range(5)}

def rankings(lo,hi,B,key,seed):
    # S is the shared control. M is a worst-case impact for one edit.
    extent=torch.maximum(lo.abs(),hi.abs())
    shared=(extent.mean(0)*B.abs().mean(0)).expand_as(extent).reshape(-1,FF)
    magnitude=extent.reshape(-1,FF)*B.abs().amax(0)
    scores={'filtered':shared,'magnitude':magnitude}
    for name,prefix in SHUFFLES.items():
        rng=np.random.Generator(np.random.PCG64([prefix,key,seed]))
        scores[name]=torch.from_numpy(rng.random(shared.shape))
    eligible,orders={},{}
    assert not ((magnitude>0)&(shared<=0)).any()
    for name,value in scores.items():
        mask=magnitude>0
        eligible[name]=mask
        orders[name]=torch.argsort(value.masked_fill(~mask,-1.),dim=1,descending=True,stable=True)
    return eligible,orders

# %% certificate
def certify(z,B,lo,hi,picked):
    win=z.argmax(1)
    diff=B[None]-B[win][:,None,:]
    lo=lo.masked_fill(picked,0)
    hi=hi.masked_fill(picked,0)
    gain=torch.maximum(diff*lo[:,None,:],diff*hi[:,None,:]).sum(-1)
    margin=z.gather(1,win[:,None])-z
    gap=margin-gain
    gap.scatter_(1,win[:,None],float('inf'))
    slack,rival=gap.min(1)
    row=torch.arange(len(z))
    return dict(pred=win,rival=rival,lead=margin[row,rival],gain=gain[row,rival],
                slack=slack,certified=slack>PAD),gain

# %% numpy
def numpy_inputs(weights,A,B):
    # Compute attention one head at a time using a fixed query for the equals token.
    E=weights['emb.weight']
    q,k,v=np.split(weights['qkv.weight'],3,axis=0)
    tokens=np.stack((A,B,np.broadcast_to(E[-1],A.shape)),axis=1)
    out=[]
    for i in H:
        block=slice(i*(D//HEADS),(i+1)*(D//HEADS))
        r=k[block].T@(q[block]@E[-1])/np.sqrt(D//HEADS)
        s=tokens@r
        p=np.exp(s-s.max(axis=1,keepdims=True))
        avg=(tokens*p[:,:,None]).sum(1)/p.sum(axis=1,keepdims=True)
        out.append(avg@v[block].T@weights['mix.weight'][:,block].T)
    return np.stack(out,axis=1)

def trig_edit(E,a):
    def basis(k,n):
        u=2*np.pi*k*n/P
        return np.stack((np.sin(u),np.cos(u)),axis=1)
    coefs={k:2/P*basis(k,np.arange(P)).T@E[:P] for k in range(1,9)}
    top=sorted(sorted(coefs,key=lambda k:-np.linalg.norm(coefs[k]))[:2])
    return E[a]+sum((basis(k,a+1)-basis(k,a))@coefs[k] for k in top)

def numpy_model(m,x):
    w={k:v.detach().numpy().astype(float) for k,v in m.state_dict().items()}
    E=w['emb.weight']
    a,b=x.T.numpy()
    old=numpy_inputs(w,E[a],E[b])
    new=numpy_inputs(w,trig_edit(E,a),E[b])
    def direct(t):
        h=E[-1]+(old*(1-t[None,:,None])+new*t[None,:,None]).sum(1)
        u=h@w['mlp.0.weight'].T
        hidden=np.maximum(u,0)
        z=(h+hidden@w['mlp.3.weight'].T)@w['read.weight'].T
        return z-z.mean(1,keepdims=True),u
    return direct


# %% controls
from math import comb
from hashlib import sha256
CATEGORIES=['silent','small','mixed','large']

def classify(match,E,A,L,tol):
    # A and L are measured only after the actual output has been revealed.
    return np.select([~match|(E>tol),A<=PAD,A<=tol,L<=tol],
                     ['fail','silent','small','mixed'],default='large')

def diagnostics(d):
    # d has axes (case, hidden unit, centered score).
    error=d.sum(1).abs()
    mass=d.abs().sum(1)
    peak=d.abs().amax(1)
    return error,mass,peak

def check_controls():
    terms=torch.tensor([[0,0],[.1,0],[.8,-.7],[3,-3],[3,-1],[0,0]],dtype=torch.double)*TOL
    e,a,l=diagnostics(terms[:,:,None])
    labels=classify(np.array([True]*5+[False]),e[:,0].numpy(),a[:,0].numpy(),l[:,0].numpy(),TOL)
    assert list(labels)==[*CATEGORIES,'fail','fail']
    print("Constructed controls passed",labels)
check_controls()

# %% forecast
def freeze(args,eligible,order):
    # Gather only selected terms at this stage. Ineligible padding never contributes.
    base,step,B,p,lo,hi,pair=args
    t,n,j=p.shape
    rows=torch.arange(n*t)
    head,inp=rows//n,rows%n
    picked=torch.zeros_like(eligible).scatter_(1,order[:,:CAP],True)&eligible
    assert torch.equal(picked.sum(1),eligible.sum(1).clamp_max(CAP))
    row,unit=torch.where(picked)
    i,h=inp[row],head[row]
    x=torch.relu(base[i,unit]+(step[i,:,unit]*targets[h]).sum(1))
    correction=torch.zeros_like(lo.reshape(-1,j))
    correction[row,unit]=x-p[h,i,unit]
    z=pair.reshape(-1,P)+correction@B.T
    low=lo.reshape(-1,j).masked_fill(picked,0)
    high=hi.reshape(-1,j).masked_fill(picked,0)
    c,_=certify(z,B,low,high,picked)
    pos,neg=B.T.clamp_min(0),B.T.clamp_max(0)
    lower=low@pos+high@neg
    upper=high@pos+low@neg
    radius=torch.maximum(lower.abs(),upper.abs()).amax(1)
    return picked,z,c['slack'],radius,lower,upper

# %% audit
def independent(m,xt,key,seed):
    # Evaluate all 16 head subsets with independent trigonometric and attention code.
    direct=numpy_model(m,xt)
    z,u=map(np.stack,zip(*[direct(t) for t in binary.numpy()]))
    X=np.array([[1,*v,*[v[i]*v[j] for i,j in PAIRS]] for v in binary.numpy()])
    def quadratic(V):
        return (X[11:]@np.linalg.solve(X[:11],V[:11].reshape(11,-1))).reshape(-1,V.shape[-1])
    W=m.read.weight.detach().numpy() @ m.mlp[-1].weight.detach().numpy()
    W-=W.mean(0)
    r=np.maximum(u,0)-u*(u[0]>0)
    upper=np.stack([r[(binary.numpy()<=t).all(1)].max(0) for t in targets.numpy()])
    p=quadratic(r)
    extent=np.maximum(np.abs(p),np.abs(upper.reshape(-1,FF)-p)).reshape(upper.shape)
    shared=np.tile(extent.mean(0)*np.abs(W).mean(0),(5,1))
    impact=extent.reshape(-1,FF)*np.abs(W).max(0)
    scores={'filtered':shared,'magnitude':impact}
    for name,prefix in SHUFFLES.items():
        scores[name]=np.random.default_rng([prefix,key,seed]).random(shared.shape)
    exact=r[11:].reshape(-1,FF)-p
    upper=upper.reshape(-1,FF)
    truth=z[11:].reshape(-1,P)
    def audit(mode,mask,pred,ref,slack,bound,A,L):
        idx=np.argsort(np.where(impact>0,-scores[mode],1.),axis=1,kind='stable')
        use=(idx.argsort(1)<CAP)&(impact>0)
        np.testing.assert_array_equal(use,mask.numpy())
        guess=quadratic(z)+(exact*use)@W.T
        w=guess.argmax(1)
        center=(0.5*upper-p)*(~use)
        radius=0.5*upper*(~use)
        score_bound=(np.abs(center@W.T)+radius@np.abs(W.T)).max(1)
        margins=[]
        for j in range(P):
            vec=W[w]-W[j]
            lower=guess.max(1)-guess[:,j]+(vec*center-np.abs(vec)*radius).sum(1)
            margins.append(np.where(w==j,np.inf,lower))
        residual=np.abs(exact*(~use))
        mass=residual@np.abs(W.T)
        peak=np.max(residual[:,:,None]*np.abs(W.T),axis=1)
        errors=[np.max(np.abs(a-b.numpy())) for a,b in
                [(truth,ref),(guess,pred),(np.min(margins,axis=0),slack),
                 (score_bound,bound),(mass,A),(peak,L)]]
        assert max(errors)<PAD
        return float(max(errors))
    return audit

# %% diagnose
def chance(n,m):
    if n<=CAP:return 1.
    return comb(n-m,CAP-m)/comb(n,CAP) if m<=CAP else 0.

@torch.no_grad()
def analyze(key,seed,m):
    m=m.double().eval()
    x,y,tr,te=split_pairs(P,key)
    xt=x[te]
    old,new,top,baseline,args=prepare(m,xt)
    original=m(xt)
    torch.testing.assert_close(original-original.mean(1,keepdim=True),baseline,atol=PAD,rtol=0)
    base,step,B,p,lo,hi,pair=args
    eligible,orders=rankings(lo,hi,B,key,seed)
    plans={mode:freeze(args,eligible[mode],order) for mode,order in orders.items()}
    digests={k:sha256(b''.join(v.numpy().tobytes() for v in plan)).hexdigest()
             for k,plan in plans.items()}
    # Reveal targets only after locking all seven selections, scores and bounds.
    ref=forward_replays(m,old,new,targets).reshape(-1,P)
    delta=hinge(base,step,targets)-p
    assert (delta>=lo-PAD).all() and (delta<=hi+PAD).all()
    full=pair.reshape(-1,P)+delta.reshape(-1,FF)@B.T
    torch.testing.assert_close(ref,full,atol=PAD,rtol=0)
    d=delta.reshape(-1,FF,1)*B.T[None]
    effect=d.abs().amax(2)>PAD
    assert not (effect&~eligible['filtered']).any()
    n=eligible['filtered'].sum(1)
    count=effect.sum(1)
    pr=[chance(int(i),int(j)) for i,j in zip(n,count)]
    audit=independent(m,xt,key,seed)
    base_frame=pd.DataFrame(dict(split_seed=key,seed=seed,
        a=xt[:,0].repeat(5),b=xt[:,1].repeat(5),
        heads=np.repeat([label(h) for h in GROUPS[11:]],len(xt)),
        possible=n,material=count,probability=pr,actual=ref.argmax(1)))
    outputs=[]; detail=[]; checks=[]
    for mode,(mask,z,slack,radius,lower,upper) in plans.items():
        diff=ref-z
        assert (diff>=lower-PAD).all() and (diff<=upper+PAD).all()
        omitted=d.masked_fill(mask[:,:,None],0)
        torch.testing.assert_close(omitted.sum(1),diff,atol=PAD,rtol=0)
        e,a,l=diagnostics(omitted)
        discrepancy=audit(mode,mask,z,ref,slack,radius,a,l)
        checks.append(dict(split_seed=key,seed=seed,policy=mode,rows=len(z),
            max_difference=discrepancy,forecast_digest=digests[mode]))
        f=base_frame.copy()
        idx=a.argmax(1)
        for k,v in dict(pred=z.argmax(1),used=mask.sum(1),missed=(effect&~mask).sum(1),
                        E=diff.abs().amax(1),A=a.amax(1),L=l.amax(1),radius=radius,
                        slack=slack,mass_class=idx,net_at_mass=e[torch.arange(len(e)),idx]).items():
            f[k]=v.numpy()
        f['policy']=mode
        f['winner']=f.pred==f.actual
        assert not ((f.slack>PAD)&~f.winner).any()
        assert (f.E<=f.radius+PAD).all()
        outputs.append(f)
        # One set of 17 rows for every difficult strict match at any tested tolerance.
        ok=(f.possible>CAP)&f.winner&(f.E<=max(TOLS))
        ids=np.flatnonzero(ok)
        if len(ids):
            g=f.loc[ok,['split_seed','seed','a','b','heads','policy','E']]
            g=g.loc[g.index.repeat(P)].reset_index(drop=True)
            g['score']=np.tile(np.arange(P),len(ids))
            for k,v in dict(abs_sum=e,sum_abs=a,largest=l).items():
                g[k]=v[ids].flatten().numpy()
            detail.append(g)
    fits=dict(split_seed=key,seed=seed,frequencies=str(top),correct=int((original.argmax(1)==y[te]).sum()),n=len(xt))
    return outputs,detail,checks,fits

frames=[]; scores=[]; audits=[]; models=[]
for (_,key,s),model in bank.items():
    f,g,c,info=analyze(key,s,model)
    frames.extend(f); scores.extend(g); audits.extend(c); models.append(info)
cases=pd.concat(frames,ignore_index=True)
detail=pd.concat(scores,ignore_index=True)
checks=pd.DataFrame(audits)
models=pd.DataFrame(models)
print(models.to_string(index=False))
print("Independent rows",checks.rows.sum(),"· largest difference",checks.max_difference.max())

# %% aggregate
IDENTITY=['split_seed','seed','a','b','heads']
assert not cases.duplicated(IDENTITY+['policy']).any()
assert len(cases)==2040*7
def groups(f):
    hard=f.possible>CAP
    four=f.heads=='H0+H1+H2+H3'
    yield 'all',f
    yield 'difficult',f[hard]
    yield 'triples',f[hard&~four]
    yield 'four',f[hard&four]
    for (key,s),g in f[hard].groupby(['split_seed','seed']):
        yield f'{key}-{s}',g

def outcomes(f,tol):
    f=f.copy()
    f['diagnosis']=classify(f.winner,f.E,f.A,f.L,tol)
    f['strict']=f.diagnosis!='fail'
    f['cert']=(f.radius+PAD<=tol)&(f.slack>PAD)
    assert not (f.cert&~f.strict).any()
    return f

def summarize(f):
    return dict(n=len(f),winner=f.winner.sum(),strict=f.strict.sum(),
        certified=f.cert.sum(),false_cert=(f.cert&~f.strict).sum(),
        median_E=f.E.median(),worst_E=f.E.max(),median_A=f.A.median(),
        mean_material=f.material.mean(),expected=f.probability.sum(),
        complete=(f.missed==0).sum(),
        **{c:(f.diagnosis==c).sum() for c in CATEGORIES})

results=[]; comparisons=[]
for tol in sorted(TOLS):
    for group,f in groups(outcomes(cases,tol)):
        tag=dict(tol=tol,group=group)
        for policy,g in f.groupby('policy'):
            results.append(dict(**tag,policy=policy,**summarize(g)))
        d=f.pivot(index=IDENTITY,columns='policy',values='diagnosis')
        assert not d.isna().any().any()
        for method in SHUFFLES:
            for control in ['magnitude','filtered']:
                wins=(d[method]!='fail')&(d[control]=='fail')
                losses=(d[method]=='fail')&(d[control]!='fail')
                comparisons.append(dict(**tag,method=method,control=control,n=len(d),
                    gains=wins.sum(),losses=losses.sum(),net=wins.sum()-losses.sum(),
                    both=((d[method]!='fail')&(d[control]!='fail')).sum(),
                    **{c:((d[method]==c)&wins).sum() for c in CATEGORIES}))
results=pd.DataFrame(results)
comparisons=pd.DataFrame(comparisons)
print(results.query("group=='difficult' and tol==0.0001").to_string(index=False))
print(comparisons.query("group=='difficult' and method=='shuffle'").to_string(index=False))

# %% save
tables={'Phase_13_Results':results,'Phase_13_Pairs':comparisons,
        'cases':outcomes(cases,TOL),'scores':detail,'audit':checks,
        'models':models,'splits':splits}
for name,table in tables.items():
    table.to_csv(folder/(name+'.csv'),index=False)
print('Saved',len(tables),'tables.')

# %% exploratory
# Post hoc grouping suggested by the distribution of near-exact matches.
hard=outcomes(cases[cases.possible>CAP],TOL)
hard['pool']=np.where(hard.possible<=68,'65 to 68','69 or more')
bands=hard.groupby(['policy','pool']).agg(
    n=('strict','size'),matches=('strict','sum'),median_E=('E','median'),
    complete=('missed',lambda s:(s==0).sum()),expected=('probability','sum')).reset_index()
print(bands.to_string(index=False))
bands.to_csv(folder/'exploratory.csv',index=False)
