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
KEYS=(1714,1715)
D,HEADS,FF,DROP=48,4,128,0.25
STEPS,LR,WD=6000,.003,1.0
TOL=1e-4
CACHE=Path("Phase_12_Experiment.zip")  # Optional. Set to None to train everything.
base_dir=Path("phase_12_runs")
base_dir.mkdir(exist_ok=True)
folder=Path(tempfile.mkdtemp(dir=base_dir,prefix="ranks_"))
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
CAPS=(8,16,32,64,96,128)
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
PRIMARY=('shared','filtered','magnitude','shuffle')
SHUFFLES={('shuffle' if i==0 else f'shuffle{i+1}'):1200+i for i in range(5)}

def rankings(lo,hi,B,key,seed):
    # S is the shared control. M is a worst-case impact for one edit.
    extent=torch.maximum(lo.abs(),hi.abs())
    shared=(extent.mean(0)*B.abs().mean(0)).expand_as(extent).reshape(-1,FF)
    magnitude=extent.reshape(-1,FF)*B.abs().amax(0)
    scores={'shared':shared,'filtered':shared,'magnitude':magnitude}
    for name,prefix in SHUFFLES.items():
        rng=np.random.Generator(np.random.PCG64([prefix,key,seed]))
        scores[name]=torch.from_numpy(rng.random(shared.shape))
    eligible,orders={},{}
    assert not ((magnitude>0)&(shared<=0)).any()
    for name,value in scores.items():
        mask=(shared if name=='shared' else magnitude)>0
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

# %% policy
def policy(base,step,B,p,lo,hi,pair,eligible,order,tolerance):
    # Score intervals are computed from omitted units. Exact terms are gathered
    # only for active rows in the next batch. Each row represents one edit.
    T,N,J=p.shape
    n=T*N
    edit=torch.arange(T).repeat_interleave(N)
    inp=torch.arange(N).repeat(T)
    picked=torch.zeros(n,J,dtype=torch.bool)
    z=pair.reshape(n,P).clone()
    live=torch.ones(n,dtype=torch.bool)
    last=torch.zeros(n,dtype=torch.long)
    bounds=z.new_zeros(n,P)
    lower=z.new_zeros(n,P)
    upper=z.new_zeros(n,P)
    record={}
    out={}
    for k in range(8,FF+1,8):
        rows=torch.where(live)[0]
        if len(rows):
            j=order[rows,k-8:k]
            row=rows[:,None].expand_as(j)
            ok=eligible[row,j]
            row,j=row[ok],j[ok]
            t,i=edit[row],inp[row]
            assert not picked[row,j].any()
            r=torch.relu(base[i,j]+(step[i,:,j]*targets[t]).sum(1))
            delta=(r-p[t,i,j])[:,None]*B.T[j]
            z.index_add_(0,row,delta)
            picked[row,j]=True
            last[rows]=k
            a=lo[edit[rows],inp[rows]].masked_fill(picked[rows],0)
            b=hi[edit[rows],inp[rows]].masked_fill(picked[rows],0)
            check,gain=certify(z[rows],B,a,b,picked[rows])
            bounds[rows]=gain
            pos,neg=B.clamp_min(0).T,B.clamp_max(0).T
            lower[rows]=a@pos+b@neg
            upper[rows]=b@pos+a@neg
            R=torch.maximum(lower[rows].abs(),upper[rows].abs()).amax(1)
            check['radius']=R
            for name,v in check.items():
                if name not in record:record[name]=v.new_empty(n)
                record[name][rows]=v
            if tolerance is not None:
                stop=check['certified'] & (R+PAD<=tolerance)
                live[rows[stop]]=False
        if k in CAPS:
            snapshot={name:v.clone() for name,v in record.items()}
            snapshot.update(used=picked.sum(1),checked_at=last.clone())
            out[k]=(z.clone(),snapshot,bounds.clone(),lower.clone(),upper.clone())
    return out

# %% evaluate
@torch.no_grad()
def one_model(key,seed,m):
    m=m.double().eval()
    x,y,tr,te=split_pairs(P,key)
    xt=x[te]
    old,new,top,baseline,args=prepare(m,xt)
    original=m(xt)
    torch.testing.assert_close(original-original.mean(1,keepdim=True),baseline,atol=PAD,rtol=0)
    base,step,B,p,lo,hi,pair=args
    eligible,orders=rankings(lo,hi,B,key,seed)
    plans={mode:{tol:policy(*args,eligible[mode],order,tol) for tol in TOLS}
           for mode,order in orders.items()}
    full={mode:policy(*args,eligible[mode],order,None)[128] for mode,order in orders.items()}
    # Freeze all plans before evaluating the five target outputs.
    ref=forward_replays(m,old,new,targets).reshape(-1,P)
    true_delta=hinge(base,step,targets)-p
    assert (true_delta>=lo-PAD).all() and (true_delta<=hi+PAD).all()
    for mode,result in full.items():
        torch.testing.assert_close(result[0],ref,atol=PAD,rtol=0)
        assert torch.equal(result[1]['used'],eligible[mode].sum(1))
    actual=ref.argmax(1)
    orig=baseline.argmax(1)
    tag=dict(split_seed=key,seed=seed)
    data=pd.DataFrame(dict(**tag,a=xt[:,0].repeat(5),b=xt[:,1].repeat(5),
        heads=np.repeat([label(h) for h in GROUPS[11:]],len(xt)),
        original=orig.repeat(5),actual=actual,
        possible=eligible['filtered'].sum(1),common=eligible['shared'].sum(1)))
    frames=[]
    for tol in TOLS:
        for k in CAPS:
            for mode,plan in plans.items():
                z,c,gain,L,U=plan[tol][k]
                residual=ref-z
                assert (residual>=L-PAD).all() and (residual<=U+PAD).all()
                assert ((residual-residual.gather(1,c['pred'][:,None]))<=gain+PAD).all()
                assert torch.equal(c['used'],eligible[mode].sum(1).clamp_max(k).minimum(c['checked_at']))
                frame=data.copy()
                frame['policy'],frame['cap'],frame['tol']=mode,k,tol
                fields=dict(**c,worst=residual.abs().amax(1),match=c['pred']==actual)
                for col,v in fields.items():frame[col]=v.numpy()
                frame.rename(columns={'certified':'winner_cert'},inplace=True)
                frame['score_cert']=frame.radius+PAD<=tol
                frame['joint_cert']=frame.winner_cert & frame.score_cert
                frame['deferred']=~frame.joint_cert
                frame['over_cap']=frame.possible>k
                frame['cert_over_cap']=frame.joint_cert & frame.over_cap
                frame['strict']=frame.match & (frame.worst<=tol)
                frame['false_win']=frame.winner_cert & ~frame.match
                frame['false_score']=frame.score_cert & (frame.worst>tol)
                frame['false_joint']=frame.joint_cert & ~frame.strict
                frames.append(frame)
    info=dict(**tag,k1=top[0],k2=top[1],test=len(xt),correct=int((orig==y[te]).sum()))
    return pd.concat(frames,ignore_index=True),info,{mode:v.numpy() for mode,v in orders.items()}

# %% pool
def pool(df,by=()):
    group=['cap','tol','policy',*by]
    counts=['winner_cert','score_cert','joint_cert','deferred','false_win',
            'false_score','false_joint','match','strict','over_cap','cert_over_cap']
    result=df.groupby(group,as_index=False).agg(
        n=('used','size'),terms=('used','sum'),mean_used=('used','mean'),
        **{v:(v,'sum') for v in counts},worst=('worst','max'))
    result['coverage']=result.joint_cert/result.n
    return result

runs,meta,orders=[],[],{}
for (_,key,s),m in bank.items():
    table,info,idx=one_model(key,s,m)
    runs.append(table)
    meta.append(info)
    orders[key,s]=idx
all_trials=pd.concat(runs,ignore_index=True)
all_trials['stratum']=np.where(all_trials.heads==label(H),'four','triples')
models=pd.DataFrame(meta)
main=all_trials.loc[all_trials.policy.isin(PRIMARY)]
totals=pd.concat([pool(main).assign(stratum='all'),pool(main,['stratum'])],ignore_index=True)
sensitivity=all_trials.loc[all_trials.policy.isin(SHUFFLES)]
shuffles=pd.concat([pool(sensitivity).assign(stratum='all'),
                    pool(sensitivity,['stratum'])],ignore_index=True)
by_model=pool(main,['split_seed','seed'])
by_edit=pool(main,['heads'])
by_both=pool(main,['split_seed','seed','stratum'])
ident=['split_seed','seed','a','b','heads']
cases=main.query('cap==64 and tol in [0.0001,0.1]')[
    ident+['policy','tol','possible','common','used','checked_at','original','actual',
           'pred','slack','radius','worst','joint_cert','strict']].copy()
print(models.to_string(index=False))
columns=['tol','stratum','policy','n','joint_cert','strict','mean_used','cert_over_cap','false_joint']
print(totals.query("cap==64 and tol!=0.01")[columns].round({'mean_used':3}).to_string(index=False))

# %% pairs
def comparisons(data):
    rows=[]
    for (cap,tol),batch in data.groupby(['cap','tol']):
        for group in ('all','triples','four'):
            f=batch if group=='all' else batch.loc[batch.stratum==group]
            for metric in ('joint_cert','strict'):
                p=f.pivot(index=ident,columns='policy',values=metric)
                assert p.shape==(len(f)//4,4) and not p.isna().any().any()
                for a,b in [('magnitude','filtered'),('filtered','shared'),('magnitude','shuffle')]:
                    rows.append(dict(cap=cap,tol=tol,stratum=group,metric=metric,
                        method=a,control=b,n=len(p),gains=(p[a]&~p[b]).sum(),
                        losses=(~p[a]&p[b]).sum(),both=(p[a]&p[b]).sum(),
                        neither=(~p[a]&~p[b]).sum()))
    return pd.DataFrame(rows)

paired=comparisons(main)
print(paired.query("cap==64 and tol!=0.01 and stratum=='all'").to_string(index=False))
print(shuffles.query("cap==64").groupby(['tol','stratum'])[['joint_cert','strict']].agg(['min','max']))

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

# %% audit
def independent_audit(bank,all_trials,orders):
    # Rebuild all 16 settings from weights. Only the audit uses true outputs upfront.
    X=np.array([[1,*v,*[v[i]*v[j] for i,j in PAIRS]] for v in binary.numpy()])
    def quadratic(V):
        beta=np.linalg.solve(X[:11],V[:11].reshape(11,-1))
        return (X[11:]@beta).reshape(-1,V.shape[-1])
    rows=[]
    for (_,key,s),m in bank.items():
        x,y,tr,te=split_pairs(P,key)
        direct=numpy_model(m,x[te])
        z,u=map(np.stack,zip(*[direct(t) for t in binary.numpy()]))
        W=m.read.weight.detach().numpy() @ m.mlp[-1].weight.detach().numpy()
        W-=W.mean(0)
        # Reconstruct the switch contribution and enumerate the vertices of each box.
        r=np.maximum(u,0)-u*(u[0]>0)
        upper=np.stack([r[(binary.numpy()<=t).all(1)].max(0) for t in targets.numpy()])
        p=quadratic(r)
        extent=np.maximum(np.abs(p),np.abs(upper.reshape(-1,FF)-p)).reshape(upper.shape)
        shared=extent.mean(0)*np.abs(W).mean(0)
        common=np.tile(shared,(5,1))
        impact=extent.reshape(-1,FF)*np.abs(W).max(0)
        scores={'shared':common,'filtered':common,'magnitude':impact}
        for name,prefix in SHUFFLES.items():
            rng=np.random.default_rng([prefix,key,s])
            scores[name]=rng.random(common.shape)
        exact=r[11:].reshape(-1,FF)-p
        upper=upper.reshape(-1,FF)
        truth=z[11:].reshape(-1,P)
        actual=truth.argmax(1)
        pair=quadratic(z)
        for mode,rank in scores.items():
            eligible=(common if mode=='shared' else impact)>0
            idx=np.argsort(np.where(eligible,-rank,1.),axis=1,kind='stable')
            np.testing.assert_array_equal(idx,orders[key,s][mode])
            pos=idx.argsort(1)
            # Enumerate all checkpoints. Find the first passing one independently.
            collected=[]
            for k in range(8,129,8):
                mask=(pos<k)&eligible
                pred=pair+(exact*mask)@W.T
                w=pred.argmax(1)
                center=(0.5*upper-p)*(~mask)
                radius=0.5*upper*(~mask)
                score_bound=(np.abs(center@W.T)+radius@np.abs(W.T)).max(1)
                margins=[]
                for j in range(P):
                    vec=W[w]-W[j]
                    lower=pred.max(1)-pred[:,j]+(vec*center-np.abs(vec)*radius).sum(1)
                    margins.append(np.where(w==j,np.inf,lower))
                slack=np.min(margins,axis=0)
                worst=np.abs(pred-truth).max(1)
                assert np.all(worst<=score_bound+PAD)
                collected.append(dict(radius=score_bound,slack=slack,pred=w,
                                      used=mask.sum(1),worst=worst))
            values={v:np.stack([item[v] for item in collected]) for v in collected[0]}
            sub=all_trials.query("split_seed==@key and seed==@s and policy==@mode")
            max_diff=0.
            n=0
            for (cap,tol),f in sub.groupby(['cap','tol']):
                valid=values['slack'][:cap//8]>PAD
                valid &= values['radius'][:cap//8]+PAD<=tol
                idx=np.where(valid.any(0),valid.argmax(0),cap//8-1)
                np.testing.assert_array_equal(f.checked_at,(idx+1)*8)
                np.testing.assert_array_equal(f.actual,actual)
                np.testing.assert_array_equal(f.possible,(impact>0).sum(1))
                np.testing.assert_array_equal(f.common,(common>0).sum(1))
                for name,v in values.items():
                    a=v[idx,np.arange(len(idx))]
                    np.testing.assert_allclose(f[name],a,atol=PAD,rtol=0)
                    max_diff=max(max_diff,float(np.max(abs(a-f[name].to_numpy()))))
                n+=len(f)
            rows.append(dict(split_seed=key,seed=s,policy=mode,checks=n,max_difference=max_diff))
    return pd.DataFrame(rows)

audit=independent_audit(bank,all_trials,orders)
assert audit.checks.sum()==len(all_trials)
print(audit.groupby('policy').agg({'checks':'sum','max_difference':'max'}))
assert not all_trials[['false_win','false_score','false_joint']].any().any()
assert len(all_trials)==len(KEYS)*len(SEEDS)*68*5*len(TOLS)*len(CAPS)*(3+len(SHUFFLES))
assert all_trials.loc[all_trials.cap==128,'joint_cert'].all()
assert (paired[['gains','losses','both','neither']].sum(axis=1)==paired.n).all()

# %% save
tables={'Phase_12_Budget_Results':totals,'Phase_12_Replay_Cases':cases,
        'Phase_12_Paired_Results':paired,'per_model':by_model,
        'per_edit':by_edit,'per_model_group':by_both,'shuffle_sensitivity':shuffles,
        'models':models,'splits':splits,'audit':audit}
for title,frame in tables.items():
    frame.to_csv(folder/(title+'.csv'),index=False)
print("Saved",len(tables),"CSV files in",folder.name)
