"""Continuous bounded adaptations of the eight optimizers, equal candidate budgets.
No test labels, no method-specific initial population, no hidden fitness evaluations.
"""
import os
for _thread_env in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_thread_env]='1'
import numpy as np
from math import gamma, sin, pi
METHODS=['WOA','GWO','HHO','SCA','TLBO','MFO','ALO']
def sort(f):return np.argsort(-f,kind='stable')
def top(p,f,q,v):
    x=np.concatenate([p,q]);y=np.r_[f,v];ix=sort(y)[:len(p)]
    return x[ix],y[ix]
def levy(rng,shape):
    b=1.5
    sigma=(gamma(1+b)*sin(pi*b/2)/(gamma((1+b)/2)*b*2**((b-1)/2)))**(1/b)
    return rng.normal(0,sigma,shape)/np.maximum(abs(rng.normal(size=shape)),1e-12)**(1/b)
def alo_walk(rng,archive,af,best,t,steps):
    n,d=archive.shape
    mass=af-af.min()+1e-12
    centers=archive[rng.choice(n,n,p=mass/mass.sum())]
    radius=.5/(1+100*t**3)
    def walk(center):
        rw=np.concatenate([np.zeros((1,n,d)),rng.choice([-1.,1.],(steps,n,d)).cumsum(0)])
        z=(rw[min(steps,1+round(t*steps))]-rw.min(0))/np.maximum(np.ptp(rw,axis=0),1e-12)
        lo=np.maximum(center-radius,0);hi=np.minimum(center+radius,1)
        return lo+z*(hi-lo)
    return (walk(centers)+walk(best))/2

def hawks(score,initial,seed,budget):
    """Batch HHO. Pay for Z only when a dive actually needs it.
    Record exactly 50-candidate checkpoints (or the chosen population size).
    """
    rng=np.random.default_rng(seed)
    p=initial.copy()
    n,d=p.shape
    seen=0
    best=None
    bf=-np.inf
    trace=[]
    buf=[]
    def evaluate(q):
        nonlocal seen,bf,best,buf
        q=np.clip(q,0,1)
        values=score(q)
        assert np.isfinite(values).all()
        offset=0
        while offset<len(q):
            end=min(len(q),offset+n-seen%n)
            idx=offset+np.argmax(values[offset:end])
            if values[idx]>bf:
                best=q[idx].copy()
                bf=float(values[idx])
            buf.append(q[offset:end].copy())
            seen+=end-offset
            offset=end
            if seen%n==0:
                trace.append((seen,bf,float(np.vstack(buf).std(0).mean())))
                buf=[]
        return q,values
    p,f=evaluate(p)
    while seen<budget:
        a=2*(budget-seen)/(budget-n)
        rabbit=best.copy()
        peer=p[rng.integers(n,size=n)]
        E=a*rng.uniform(-1,1,(n,1))
        J=2*(1-rng.random((n,1)))
        explore=abs(E)>=1
        hard=abs(E)<.5
        dive=(~explore)&(rng.random((n,1))<.5)
        q1=np.where(rng.random((n,1))<.5,
                    peer-rng.random((n,1))*abs(peer-2*rng.random((n,1))*p),
                    rabbit-p.mean(0)-rng.random((n,1))*rng.random((n,1)))
        q2=np.where(hard,rabbit-E*abs(rabbit-p),(rabbit-p)-E*abs(J*rabbit-p))
        Y=rabbit-E*abs(J*rabbit-np.where(hard,p.mean(0),p))
        ids=rng.permutation(n)[:budget-seen]
        q,v=evaluate(np.where(explore,q1,np.where(dive,Y,q2))[ids])
        accept=(~dive[ids,0])|(v>f[ids])
        p[ids[accept]]=q[accept]
        f[ids[accept]]=v[accept]
        retry=ids[~accept][:budget-seen]
        if len(retry):
            shape=(len(retry),d)
            z,zv=evaluate(Y[retry]+rng.random(shape)*levy(rng,shape))
            ok=zv>f[retry]
            p[retry[ok]]=z[ok]
            f[retry[ok]]=zv[ok]
    assert seen==budget and trace[-1][0]==budget
    return best,bf,np.array(trace)

def optimize(name,score,initial,seed,budget=5050):
    if name not in METHODS:raise ValueError(name)
    p=np.asarray(initial,float).copy()
    n,d=p.shape
    if n<3 or budget<n or (budget-n)%n:raise ValueError('Budget must be population + integer batches.')
    batches=(budget-n)//n

    if name=='HHO':return hawks(score,p,seed,budget)
    rng=np.random.default_rng(seed)
    trace=[];used=0;best=None;bf=-np.inf
    def assess(q):
        nonlocal used,best,bf
        q=np.clip(q,0,1)
        v=np.asarray(score(q))
        assert q.shape==(n,d) and v.shape==(n,) and np.isfinite(v).all()
        used+=n; i=v.argmax()
        if v[i]>bf:bf=float(v[i]);best=q[i].copy()
        trace.append((used,bf,float(q.std(axis=0).mean())))
        return q,v
    p,f=assess(p)
    archive,af=p[sort(f)],f[sort(f)]
    while used<budget:
        t=(used-n)/max(budget-n,1)
        a=2*(1-t)
        r=rng.random(p.shape)
        peer=p[rng.integers(n,size=n)]
        if name=='WOA':
            A=a*rng.uniform(-1,1,(n,1));C=2*rng.random((n,1))
            target=np.where(abs(A)<1,best,peer)
            enc=target-A*abs(C*target-p)
            l=rng.uniform(-1,1,(n,1))
            spiral=best+abs(best-p)*np.exp(l)*np.cos(2*pi*l)
            p,f=assess(np.where(rng.random((n,1))<.5,enc,spiral))
        elif name=='GWO':
            leaders=p[sort(f)[:3]].copy()
            q=np.mean([z-a*rng.uniform(-1,1,p.shape)*abs(2*rng.random(p.shape)*z-p) for z in leaders],axis=0)
            p,f=assess(q)
        elif name=='SCA':
            trig=np.where(rng.random(p.shape)<.5,np.sin(2*pi*r),np.cos(2*pi*r))
            p,f=assess(p+a*trig*abs(2*rng.random(p.shape)*best-p))
        elif name=='TLBO':
            teacher=p[f.argmax()]
            q,v=assess(p+r*(teacher-rng.integers(1,3,(n,1))*p.mean(0)))
            ok=v>f;p=np.where(ok[:,None],q,p);f=np.where(ok,v,f)
            if used==budget: break
            j=rng.integers(n-1,size=n);j+=j>=np.arange(n)
            q,v=assess(p+rng.random(p.shape)*np.where((f>f[j])[:,None],p-p[j],p[j]-p))
            ok=v>f;p=np.where(ok[:,None],q,p);f=np.where(ok,v,f)
        elif name=='ALO':
            p,f=assess(alo_walk(rng,archive,af,best,t,batches))
            archive,af=top(archive,af,p,f)
        else:
            # MFO: moths are distinct from the historical flame list. Never replace
            # the moth array by the sorted flames before a spiral step.
            u=t
            active=max(1,int(round(n-(n-1)*u)))
            flame=archive[np.minimum(np.arange(n),active-1)]
            l=rng.uniform(-1-u,1,p.shape)
            q=flame+abs(flame-p)*np.exp(l)*np.cos(2*pi*l)
            p,f=assess(q)
            archive,af=top(archive,af,p,f)
    assert used==budget and trace[-1][0]==budget
    assert np.min(np.diff([r[1] for r in trace]),initial=0)>=0
    return best,bf,np.asarray(trace)

import pandas as pd
OBJ=['Relevance','Diversity','Novelty','Priority','Coverage']
BASE=np.array([[.30,.20,.15,.15,.20],[.35,.10,.05,.30,.20]])
def novelty(y,g):
    count=pd.DataFrame(y>=2).groupby(g).max().sum().to_numpy()
    n=len(np.unique(g))
    return np.log2((n+1)/(count+1))/np.log2(n+1)

def weights(p,k,q,scale=1):
    w=((1-p[:,None])*BASE[0]+p[:,None]*BASE[1])*scale
    if k==1:w[:,1]=0
    w[q.sum(1)==0,4]=0
    return w/w.sum(1,keepdims=True)

def evaluate(L,d,A,D,scale=1,eta=.30):
    n,k=L.shape
    r=np.arange(n)[:,None]
    assert 1<=k<=10 and np.issubdtype(L.dtype,np.integer)
    assert L.min()>=0 and L.max()<len(D) and d['ok'][r,L].all()
    assert (np.diff(np.sort(L),axis=1)>0).all()
    q=d['q']
    z=1/np.log2(np.arange(2,k+2))
    pr=eta*d['static'][r,L]+(1-eta)*d['dyn'][r,L]
    i,j=np.triu_indices(k,1)
    div=D[L[:,i],L[:,j]].mean(1) if k>1 else np.full(n,np.nan)
    den=q.sum(1)
    cov=(q*A[L].max(1)).sum(1)/np.where(den>0,den,np.nan)
    f=np.column_stack([d['rel'][r,L]@(z/z.sum()),div,d['nov'][r,L].mean(1),pr@(z/z.sum()),cov])
    w=weights(d['p'],k,q,scale)
    assert np.array_equal(np.isnan(f),w==0) and np.allclose(w.sum(1),1)
    assert np.nanmin(f)>=-1e-8 and np.nanmax(f)<=1.000001
    out=pd.DataFrame(f,columns=OBJ)
    out['Fitness']=(w*np.nan_to_num(f)).sum(1)
    return out

def external(L,y):
    k=L.shape[1]
    hit=np.take_along_axis(y,L,1)
    tp=(hit>=2).sum(1)
    m=(y>=2).sum(1)
    def dcg(a):return ((2.**a-1)/np.log2(np.arange(2,k+2))).sum(1)
    ideal=dcg(np.sort(y)[:,::-1][:,:k])
    return pd.DataFrame(dict(Precision=tp/k,Recall=tp/np.where(m>0,m,np.nan),
           F1=2*tp/(k+m),NDCG=dcg(hit)/np.where(ideal>0,ideal,np.nan)))

def greedy(d,A,D,k=5,scale=1,eta=.3):
    # Diagnostic only. Maximize the current prefix score at each step.
    q=d['q']; n=len(q);r=np.arange(n)
    v=d['ok'].copy()
    L=np.empty((n,k),int)
    cov=np.zeros_like(q);pair=np.zeros_like(v,float)
    pr=eta*d['static']+(1-eta)*d['dyn']
    norm=q/np.where(q.sum(1,keepdims=True)>0,q.sum(1,keepdims=True),1)
    z=1/np.log2(np.arange(2,k+2))
    for j in range(k):
        w=weights(d['p'],j+1,q,scale).T[:,:,None]
        delta=np.zeros_like(pair)
        for h in range(q.shape[1]):
            delta+=norm[:,h,None]*np.maximum(0,A[:,h]-cov[:,h,None])
        u=(w[0]*d['rel']+w[3]*pr)*z[j]/z[:j+1].sum()+w[2]*d['nov']/(j+1)+w[4]*delta
        if j:u+=w[1]*pair*2/(j*(j+1))
        s=np.where(v,u,-np.inf).argmax(1)
        L[:,j]=s;v[r,s]=False
        pair+=D[s];cov=np.maximum(cov,A[s])
    return L

def checks6():
    L=np.array([[1,0],[0,1],[0,1]])
    y=np.array([[3,1,2],[0,0,-1],[1,0,-1]])
    e=external(L,y)
    assert np.allclose(e.iloc[0],[.5,.5,.5,(1+7/np.log2(3))/(7+3/np.log2(3))])
    assert np.isnan(e.Recall[1:]).all() and np.isnan(e.NDCG[1]) and e.NDCG[2]==1
    assert np.allclose(novelty(np.array([[2,0],[3,0],[0,0]]),np.array([1,1,2])),[np.log(1.5)/np.log(3),1])
    d=dict(p=np.array([0.]),q=np.array([[1.,1.]]),ok=np.ones((1,2),bool))
    for key in ['rel','static','dyn','nov']:d[key]=np.array([[1.,0.]])
    A=np.diag([1.,.5]);D=1-np.eye(2)
    a=evaluate(L[1:2],d,A,D)
    assert np.allclose(a.iloc[0,:5],[1/(1+1/np.log2(3)),1,.5,1/(1+1/np.log2(3)),.75])
    d['q']*=0
    b=evaluate(L[1:2,:1],d,A,D)
    assert np.isclose(b.Fitness[0],1) and np.isnan(b.Diversity[0]) and np.isnan(b.Coverage[0])
    try:evaluate(np.array([[0,0]]),d,A,D)
    except AssertionError:pass
    else:raise ValueError('Duplicate service accepted')
    print('Formula checks passed')

from pathlib import Path
import hashlib,time,json,itertools
POP=50
BUDGET=5050
POINTS=[50,250,500,1000,2000,3000,4000,5050]
KEYS=['ok','static','p','q','rel','dyn','nov']
class Ranked:
    def __init__(self,d,A,D,k,tie):
        self.k=k
        self.ids=tie[d['ok'][0,tie]]
        self.cache={}
        self.calls=0
        self.A=A;self.D=D
        self.i,self.j=np.triu_indices(k,1)
        w=weights(d['p'],k,d['q'])[0]
        self.q=d['q'][0]
        self.cover=w[4]/self.q.sum() if self.q.sum()>0 else 0
        self.div=w[1]/max(1,len(self.i))
        disc=1/np.log2(np.arange(2,k+2))
        u=w[0]*d['rel'][0]+w[3]*(.3*d['static'][0]+.7*d['dyn'][0])
        self.linear=(disc/disc.sum())[:,None]*u+w[2]*d['nov'][0]/k
    def decode(self,x):
        return self.ids[np.argsort(-x[:,self.ids],axis=1,kind='stable')[:,:self.k]]
    def values(self,L):
        v=self.linear[np.arange(self.k),L].sum(1)
        if self.k>1:v+=self.div*self.D[L[:,self.i],L[:,self.j]].sum(1)
        v+=self.cover*(self.A[L].max(1)*self.q).sum(1)
        return v
    def __call__(self,x):
        L=self.decode(x).astype('uint8')
        self.calls+=len(x)
        keys=[row.tobytes() for row in L]
        missing={key:i for i,key in enumerate(keys) if key not in self.cache}
        if missing:
            self.cache.update(zip(missing,self.values(L[list(missing.values())])))
        return np.array([self.cache[key] for key in keys])
def sample7(data,per_fold):
    rng=np.random.default_rng(42)
    selected=[]
    for f in (1,2,3):
        m=data['fold']==f
        for g in rng.choice(np.unique(data['patient'][m]),per_fold,replace=False):
            selected.append(int(rng.choice(np.flatnonzero(m&(data['patient']==g)))))
    return selected
METHODS.append('ALO-MFO')
def distance8(L,B):
    # Each row compared with the incumbent, including prefix overlaps.
    k=L.shape[1]
    matches=(L[:,:,None]==B[None,None,:])
    count=matches.sum((1,2))
    prefix=np.diagonal(matches.cumsum(1).cumsum(2),axis1=1,axis2=2)
    return .5*(1-count/(2*k-count))+.5*(1-(prefix/np.arange(1,k+1)).mean(1))

def prob8(u,floor):
    z=np.exp((u-u.max())/.5)
    return floor+(1-len(u)*floor)*z/z.sum()

def local8(rng,score,bases,credit):
    # Order-preserving re-encoding. An insertion moves one ranked item.
    ids=score.ids;k=score.k
    old=np.argsort(-bases[:,ids],axis=1,kind='stable')
    rank=ids[old]
    values=np.take_along_axis(bases[:,ids],old,axis=1)
    ops=[0] if k==1 else ([0,1] if k==2 else [0,1,2,3])
    chosen=rng.choice(ops,len(rank),p=prob8(credit[ops],.05))
    seen=set()
    for j,row in enumerate(rank):
        for attempt in range(10):
            op=chosen[j]
            i=int(rng.integers(k))
            y=row.copy()
            if op==0:
                h=int(rng.integers(k,len(row)))
                y[i],y[h]=row[h],row[i]
            else:
                h=int(rng.integers(k-1));h+=h>=i
                if op==1:y[i],y[h]=row[h],row[i]
                elif op==2:
                    y[:k]=np.insert(np.delete(row[:k],i),h,row[i])
                else:
                    a,b=sorted((i,h))
                    y[a:b+1]=row[a:b+1][::-1]
            key=y[:k].tobytes()
            if key not in seen:break
            if k==2:chosen[j]=0
        seen.add(key)
        row[:]=y
    # Tied keys can otherwise undo a move under stable decoding.
    tied=(np.diff(values,axis=1)==0).any(1)
    values[tied]=.999999*values[tied]+.000001*np.linspace(1.,0.,len(ids))
    out=bases.copy()
    np.put_along_axis(out,rank,values,axis=1)
    assert np.array_equal(score.decode(out),rank[:,:k])
    return out,chosen

def credit8(memory,op,delta):
    for j in np.unique(op):
        diff=delta[op==j]
        reward=.5*(diff>0).mean()+.5*np.tanh(np.maximum(diff,0)/.01).mean()
        memory[j]=.8*memory[j]+.2*reward

def hybrid8(score,initial,seed,budget,variant="ALO-MFO"):
    rng=np.random.default_rng(seed)
    p=initial.copy();n,d=p.shape
    assert n==50 and budget%n==0
    f=score(p)
    bf=f.max();best=p[f.argmax()].copy()
    archive,af=p[sort(f)],f[sort(f)]
    tr=[(n,bf)];score.audit=[]
    mem=np.zeros(3);moves=np.zeros(4)
    stall=0
    while score.calls<budget:
        t=(score.calls-n)/(budget-n)
        B=score.decode(best[None,:])[0]
        olddist=distance8(score.decode(p),B)
        D=olddist.mean();st=min(stall/500,1.)
        temp=.05*(1-t)**2*(1+.5*(1-D)+.5*st)+.0001
        probs=prob8(mem+np.array([.5*(1-t)+.3*(1-D),.25*D+.25*t,.6*t+.35*st]),.10)
        if variant=='FixedOperators':probs=np.ones(3)/3
        if variant=='NoLocal':
            probs[2]=0;probs/=probs.sum()
        op=rng.choice(3,n,p=probs)
        restart=stall>=500 and variant!="NoRecovery"
        if restart:
            reset=sort(f)[-10:]
            op[reset]=3
        q=np.empty_like(p)
        a,m,l=[np.flatnonzero(op==j) for j in range(3)]
        if len(a):
            mass=af-af.min()+1e-12
            centers=archive[rng.choice(n,len(a),p=mass/mass.sum())]
            radius=.5/(1+100*t**3)
            def walk(center):
                rw=rng.choice([-1,1],(17,len(a),d)).cumsum(0)
                z=(rw[8]-rw.min(0))/np.maximum(np.ptp(rw,axis=0),1)
                lo=np.maximum(center-radius,0)
                return lo+z*(np.minimum(center+radius,1)-lo)
            q[a]=.5*(walk(centers)+walk(best))
        if len(m):
            active=max(1,round(n-t*(n-1)))
            flame=archive[rng.integers(active,size=len(m))]
            angle=rng.uniform(-1-t,1,(len(m),d))
            q[m]=flame+abs(flame-p[m])*np.exp(angle)*np.cos(2*pi*angle)
        if len(l):
            elite=rng.random(len(l))<.55+.4*t
            parents=np.where(elite[:,None],best,p[l])
            basef=np.where(elite,bf,f[l])
            q[l],move=local8(rng,score,parents,moves)
        if restart:
            q[reset[:4]]=rng.random((4,d))
            q[reset[4:7]]=1-p[reset[4:7]]
            q[reset[7:]]=best+.02*levy(rng,(3,d))
            if variant=='NoOpposition':q[reset[4:7]]=rng.random((3,d))
            if variant=='NoLevy':q[reset[7:]]=rng.random((3,d))
        q=np.clip(q,0,1)
        v=score(q)
        delta=v-f
        gain=delta.copy()
        if len(l):
            gain[l]=v[l]-basef
            credit8(moves,move,gain[l])
        credit8(mem,op[op<3],gain[op<3])
        diff=distance8(score.decode(q),B)
        take=(delta>0)|((delta==0)&(diff>olddist))|((delta<0)&(rng.random(n)<np.exp(np.minimum(delta,0)/temp)))
        if restart:take[reset]=True
        p[take]=q[take];f[take]=v[take]
        archive,af=top(archive,af,q,v)
        stall=0 if restart else stall
        if v.max()>bf:
            bf=v.max();best=q[v.argmax()].copy();stall=0
        else:stall+=n
        tr.append((score.calls,bf))
        score.audit.append(dict(FE=score.calls,Best=bf,Distance=D,Temperature=temp,
            P_ALO=probs[0],P_MFO=probs[1],P_Local=probs[2],ALO=len(a),MFO=len(m),Local=len(l),
            Recovery=int((op==3).sum()),Accepted=int(take.sum())))
    return best,bf,np.asarray(tr)


# V18.9.1: exact integer random walks, cooperative score batching.
# NumPy choice draws identical indices for int8 vs float64 choice arrays.
def normalized_walk_fast(rng,shape,point,include_zero):
    # All walk positions lie in [-100,100]. Int16 is exact.
    rw=rng.choice(np.array([-1,1],dtype=np.int8),shape).cumsum(axis=0,dtype=np.int16)
    lo=rw.min(0);hi=rw.max(0)
    if include_zero:
        lo=np.minimum(lo,0);hi=np.maximum(hi,0)
    return (rw[point]-lo)/np.maximum(hi-lo,1e-12)

def alo_walk_fast(rng,archive,af,best,t,steps):
    n,d=archive.shape
    mass=af-af.min()+1e-12
    centers=archive[rng.choice(n,n,p=mass/mass.sum())]
    radius=.5/(1+100*t**3)
    def walk(center):
        z=normalized_walk_fast(rng,(steps,n,d),min(steps,1+round(t*steps))-1,True)
        lo=np.maximum(center-radius,0);hi=np.minimum(center+radius,1)
        return lo+z*(hi-lo)
    return (walk(centers)+walk(best))/2

class BatchScore(Ranked):
    # Defer only uncached ordered-list scores to the batch evaluator.
    def prepare(self,x):
        self.calls+=len(x)
        assert self.calls<=BUDGET and np.isfinite(x).all()
        L=self.decode(x).astype('uint8')
        keys=[row.tobytes() for row in L]
        missing={key:i for i,key in enumerate(keys) if key not in self.cache}
        return keys,list(missing),L[list(missing.values())]
    def finish(self,keys,missing,v):
        self.cache.update(zip(missing,v))
        return np.array([self.cache[key] for key in keys],dtype=np.float64)

class TensorBatch:
    """One same-K batch. Parameters stay on device; each round sends ordered
    lists and owners only. Cached duplicate proposals still consume budget."""
    def __init__(self,scores,device='cuda',dtype='float64'):
        import torch
        self.t=torch;self.device=torch.device(device);self.dtype=getattr(torch,dtype)
        self.k=scores[0].k
        assert all(s.k==self.k for s in scores)
        def arr(x):return torch.as_tensor(np.asarray(x),dtype=self.dtype,device=self.device)
        self.A=arr(scores[0].A);self.D=arr(scores[0].D)
        self.linear=arr([s.linear for s in scores])
        self.q=arr([s.q for s in scores]);self.div=arr([s.div for s in scores])
        self.cover=arr([s.cover for s in scores])
        self.rank=torch.arange(self.k,device=self.device)
        self.i,self.j=torch.triu_indices(self.k,self.k,1,device=self.device)
        self.transfers=0;self.uncached=0
    def forward(self,owner,L):
        v=self.linear[owner[:,None],self.rank,L].sum(1)
        if self.k>1:
            v=v+self.div[owner]*self.D[L[:,self.i],L[:,self.j]].sum(1)
        return v+self.cover[owner]*(self.A[L].amax(1)*self.q[owner]).sum(1)
    def score(self,prepared):
        counts=[len(p[2]) for p in prepared]
        if sum(counts)==0:return [np.empty(0) for _ in prepared]
        owners=np.repeat(np.arange(len(counts)),counts)
        lists=np.concatenate([p[2] for p in prepared])
        # Copy only the compact list/owner indices. No CPU/GPU model transfer.
        owner=self.t.as_tensor(owners,device=self.device,dtype=self.t.long)
        L=self.t.as_tensor(lists,device=self.device,dtype=self.t.long)
        self.transfers+=1;self.uncached+=len(lists)
        with self.t.inference_mode():
            v=self.forward(owner,L).cpu().numpy()
        return np.split(v,np.cumsum(counts)[:-1])

def hawks_batch(score, initial, seed, budget):
    """Batch HHO. Pay for Z only when a dive actually needs it.
    Record exactly 50-candidate checkpoints (or the chosen population size).
    """
    rng = np.random.default_rng(seed)
    p = initial.copy()
    n, d = p.shape
    seen = 0
    best = None
    bf = -np.inf
    trace = []
    buf = []

    def evaluate(q):
        nonlocal seen, bf, best, buf
        q = np.clip(q, 0, 1)
        values = (yield q)
        assert np.isfinite(values).all()
        offset = 0
        while offset < len(q):
            end = min(len(q), offset + n - seen % n)
            idx = offset + np.argmax(values[offset:end])
            if values[idx] > bf:
                best = q[idx].copy()
                bf = float(values[idx])
            buf.append(q[offset:end].copy())
            seen += end - offset
            offset = end
            if seen % n == 0:
                trace.append((seen, bf, float(np.vstack(buf).std(0).mean())))
                buf = []
        return (q, values)
    p, f = (yield from evaluate(p))
    while seen < budget:
        a = 2 * (budget - seen) / (budget - n)
        rabbit = best.copy()
        peer = p[rng.integers(n, size=n)]
        E = a * rng.uniform(-1, 1, (n, 1))
        J = 2 * (1 - rng.random((n, 1)))
        explore = abs(E) >= 1
        hard = abs(E) < 0.5
        dive = ~explore & (rng.random((n, 1)) < 0.5)
        q1 = np.where(rng.random((n, 1)) < 0.5, peer - rng.random((n, 1)) * abs(peer - 2 * rng.random((n, 1)) * p), rabbit - p.mean(0) - rng.random((n, 1)) * rng.random((n, 1)))
        q2 = np.where(hard, rabbit - E * abs(rabbit - p), rabbit - p - E * abs(J * rabbit - p))
        Y = rabbit - E * abs(J * rabbit - np.where(hard, p.mean(0), p))
        ids = rng.permutation(n)[:budget - seen]
        q, v = (yield from evaluate(np.where(explore, q1, np.where(dive, Y, q2))[ids]))
        accept = ~dive[ids, 0] | (v > f[ids])
        p[ids[accept]] = q[accept]
        f[ids[accept]] = v[accept]
        retry = ids[~accept][:budget - seen]
        if len(retry):
            shape = (len(retry), d)
            z, zv = (yield from evaluate(Y[retry] + rng.random(shape) * levy(rng, shape)))
            ok = zv > f[retry]
            p[retry[ok]] = z[ok]
            f[retry[ok]] = zv[ok]
    assert seen == budget and trace[-1][0] == budget
    return (best, bf, np.array(trace))

def optimize_batch(name, score, initial, seed, budget=5050):
    if name not in METHODS:
        raise ValueError(name)
    p = np.asarray(initial, float).copy()
    n, d = p.shape
    if n < 3 or budget < n or (budget - n) % n:
        raise ValueError('Budget must be population + integer batches.')
    batches = (budget - n) // n
    if name == 'HHO':
        return (yield from hawks_batch(score, p, seed, budget))
    rng = np.random.default_rng(seed)
    trace = []
    used = 0
    best = None
    bf = -np.inf

    def assess(q):
        nonlocal used, best, bf
        q = np.clip(q, 0, 1)
        v = np.asarray((yield q))
        assert q.shape == (n, d) and v.shape == (n,) and np.isfinite(v).all()
        used += n
        i = v.argmax()
        if v[i] > bf:
            bf = float(v[i])
            best = q[i].copy()
        trace.append((used, bf, float(q.std(axis=0).mean())))
        return (q, v)
    p, f = (yield from assess(p))
    archive, af = (p[sort(f)], f[sort(f)])
    while used < budget:
        t = (used - n) / max(budget - n, 1)
        a = 2 * (1 - t)
        r = rng.random(p.shape)
        peer = p[rng.integers(n, size=n)]
        if name == 'WOA':
            A = a * rng.uniform(-1, 1, (n, 1))
            C = 2 * rng.random((n, 1))
            target = np.where(abs(A) < 1, best, peer)
            enc = target - A * abs(C * target - p)
            l = rng.uniform(-1, 1, (n, 1))
            spiral = best + abs(best - p) * np.exp(l) * np.cos(2 * pi * l)
            p, f = (yield from assess(np.where(rng.random((n, 1)) < 0.5, enc, spiral)))
        elif name == 'GWO':
            leaders = p[sort(f)[:3]].copy()
            q = np.mean([z - a * rng.uniform(-1, 1, p.shape) * abs(2 * rng.random(p.shape) * z - p) for z in leaders], axis=0)
            p, f = (yield from assess(q))
        elif name == 'SCA':
            trig = np.where(rng.random(p.shape) < 0.5, np.sin(2 * pi * r), np.cos(2 * pi * r))
            p, f = (yield from assess(p + a * trig * abs(2 * rng.random(p.shape) * best - p)))
        elif name == 'TLBO':
            teacher = p[f.argmax()]
            q, v = (yield from assess(p + r * (teacher - rng.integers(1, 3, (n, 1)) * p.mean(0))))
            ok = v > f
            p = np.where(ok[:, None], q, p)
            f = np.where(ok, v, f)
            if used == budget:
                break
            j = rng.integers(n - 1, size=n)
            j += j >= np.arange(n)
            q, v = (yield from assess(p + rng.random(p.shape) * np.where((f > f[j])[:, None], p - p[j], p[j] - p)))
            ok = v > f
            p = np.where(ok[:, None], q, p)
            f = np.where(ok, v, f)
        elif name == 'ALO':
            p, f = (yield from assess(alo_walk_fast(rng, archive, af, best, t, batches)))
            archive, af = top(archive, af, p, f)
        else:
            u = t
            active = max(1, int(round(n - (n - 1) * u)))
            flame = archive[np.minimum(np.arange(n), active - 1)]
            l = rng.uniform(-1 - u, 1, p.shape)
            q = flame + abs(flame - p) * np.exp(l) * np.cos(2 * pi * l)
            p, f = (yield from assess(q))
            archive, af = top(archive, af, p, f)
    assert used == budget and trace[-1][0] == budget
    assert np.min(np.diff([r[1] for r in trace]), initial=0) >= 0
    return (best, bf, np.asarray(trace))

def hybrid8_batch(score, initial, seed, budget, variant='ALO-MFO'):
    rng = np.random.default_rng(seed)
    p = initial.copy()
    n, d = p.shape
    assert n == 50 and budget % n == 0
    f = (yield p)
    bf = f.max()
    best = p[f.argmax()].copy()
    archive, af = (p[sort(f)], f[sort(f)])
    tr = [(n, bf)]
    score.audit = []
    mem = np.zeros(3)
    moves = np.zeros(4)
    stall = 0
    while score.calls < budget:
        t = (score.calls - n) / (budget - n)
        B = score.decode(best[None, :])[0]
        olddist = distance8(score.decode(p), B)
        D = olddist.mean()
        st = min(stall / 500, 1.0)
        temp = 0.05 * (1 - t) ** 2 * (1 + 0.5 * (1 - D) + 0.5 * st) + 0.0001
        probs = prob8(mem + np.array([0.5 * (1 - t) + 0.3 * (1 - D), 0.25 * D + 0.25 * t, 0.6 * t + 0.35 * st]), 0.1)
        if variant == 'FixedOperators':
            probs = np.ones(3) / 3
        if variant == 'NoLocal':
            probs[2] = 0
            probs /= probs.sum()
        op = rng.choice(3, n, p=probs)
        restart = stall >= 500 and variant != 'NoRecovery'
        if restart:
            reset = sort(f)[-10:]
            op[reset] = 3
        q = np.empty_like(p)
        a, m, l = [np.flatnonzero(op == j) for j in range(3)]
        if len(a):
            mass = af - af.min() + 1e-12
            centers = archive[rng.choice(n, len(a), p=mass / mass.sum())]
            radius = 0.5 / (1 + 100 * t ** 3)

            def walk(center):
                rw = rng.choice([-1, 1], (17, len(a), d)).cumsum(0)
                z = (rw[8] - rw.min(0)) / np.maximum(np.ptp(rw, axis=0), 1)
                lo = np.maximum(center - radius, 0)
                return lo + z * (np.minimum(center + radius, 1) - lo)
            q[a] = 0.5 * (walk(centers) + walk(best))
        if len(m):
            active = max(1, round(n - t * (n - 1)))
            flame = archive[rng.integers(active, size=len(m))]
            angle = rng.uniform(-1 - t, 1, (len(m), d))
            q[m] = flame + abs(flame - p[m]) * np.exp(angle) * np.cos(2 * pi * angle)
        if len(l):
            elite = rng.random(len(l)) < 0.55 + 0.4 * t
            parents = np.where(elite[:, None], best, p[l])
            basef = np.where(elite, bf, f[l])
            q[l], move = local8(rng, score, parents, moves)
        if restart:
            q[reset[:4]] = rng.random((4, d))
            q[reset[4:7]] = 1 - p[reset[4:7]]
            q[reset[7:]] = best + 0.02 * levy(rng, (3, d))
            if variant == 'NoOpposition':
                q[reset[4:7]] = rng.random((3, d))
            if variant == 'NoLevy':
                q[reset[7:]] = rng.random((3, d))
        q = np.clip(q, 0, 1)
        v = (yield q)
        delta = v - f
        gain = delta.copy()
        if len(l):
            gain[l] = v[l] - basef
            credit8(moves, move, gain[l])
        credit8(mem, op[op < 3], gain[op < 3])
        diff = distance8(score.decode(q), B)
        take = (delta > 0) | (delta == 0) & (diff > olddist) | (delta < 0) & (rng.random(n) < np.exp(np.minimum(delta, 0) / temp))
        if restart:
            take[reset] = True
        p[take] = q[take]
        f[take] = v[take]
        archive, af = top(archive, af, q, v)
        stall = 0 if restart else stall
        if v.max() > bf:
            bf = v.max()
            best = q[v.argmax()].copy()
            stall = 0
        else:
            stall += n
        tr.append((score.calls, bf))
        score.audit.append(dict(FE=score.calls, Best=bf, Distance=D, Temperature=temp, P_ALO=probs[0], P_MFO=probs[1], P_Local=probs[2], ALO=len(a), MFO=len(m), Local=len(l), Recovery=int((op == 3).sum()), Accepted=int(take.sum())))
    return (best, bf, np.asarray(tr))
# V18.9.1 experiment driver. No test-set access, no model fitting.
import argparse, sys, os, platform, zipfile, io, concurrent.futures, multiprocessing
VARIANTS=['FixedOperators','NoLocal','NoRecovery','NoOpposition','NoLevy']
METRIC_COLS=OBJ+['Fitness','Precision','Recall','F1','NDCG']

def locate_inputs(src):
    if src:return Path(src).resolve()
    root=Path.cwd()
    preferred=root/'results_v18_6'/'full_cuda_c289f8993ab8'
    if (preferred/'development_inputs.npz').is_file():return preferred
    candidates=list(root.rglob('results_v18_6/full_*/development_inputs.npz'))
    named=[p for p in candidates if p.parent.name=='full_cuda_c289f8993ab8']
    if len(named)==1:return named[0].parent
    if len(candidates)==1:return candidates[0].parent
    if root.parent.name=='V18_3':
        candidates=list(root.parent.rglob('results_v18_6/full_*/development_inputs.npz'))
        if len(candidates)==1:return candidates[0].parent
    raise FileNotFoundError('Set --src to your V18.6 full folder. Found '+str(candidates))

def load_inputs(src):
    with np.load(src/'development_inputs.npz',allow_pickle=False) as pack:data=dict(pack)
    with np.load(src/'development_grades.npz',allow_pickle=False) as pack:
        assert np.array_equal(pack['rows'],data['rows'])
        Y=pack['Y']
    A,D=data['A'],data['D']
    assert Y.shape==(3943,56) and np.array_equal(data['ok'],Y>=0)
    assert data['ok'].sum(1).min()>=10 and len(np.unique(data['patient']))==392
    assert len(np.unique(data['rows']))==3943 and A.shape==(56,16) and D.shape==(56,56)
    assert np.allclose(D,D.T)
    for key in ['q','p','rel','static','dyn','nov','A','D']:
        assert np.isfinite(data[key]).all()
    return data,Y

def make_generator(job,score):
    name=job['info']['Method']
    seed=np.random.SeedSequence(job['seed'])
    args=(score,job['initial'],seed,BUDGET)
    if name=='ALO-MFO' or name in VARIANTS:return hybrid8_batch(*args,name)
    return optimize_batch(name,*args)

def validate_walk():
    rng=np.random.default_rng(42);arc=rng.random((50,56));af=rng.random(50);best=arc[af.argmax()]
    for t in (0.,.17,.54,.99,1.):
        a,b=[np.random.default_rng(987) for _ in range(2)]
        x=alo_walk(a,arc,af,best,t,100);y=alo_walk_fast(b,arc,af,best,t,100)
        assert np.array_equal(x,y) and a.bit_generator.state==b.bit_generator.state
    print('Exact ALO random-walk check passed',flush=True)

SENSORS={'P':['Systolic_BP (mmHg)','Diastolic_BP (mmHg)'],'H':['Heart_Rate (bpm)'],
         'T':['Temperature (°C)'],'B':['Battery_Level (%)']}
NEEDS=['High BP','Low BP','High HR','Low HR','High temperature','Low temperature',
       'Low battery','BP variation','HR variation','Temperature variation',
       'Persistent BP flag','Persistent HR flag','Persistent temperature flag',
       'Personal deviation','Multi-signal flag','Routine monitoring']
NAMES=[f'N{i+1}' for i in range(16)]
def catalog():
    rows=[]; coverage=[]
    for line in (ROOT/'services.txt').read_text(encoding='utf8').splitlines():
        if not line or line.startswith('#'):continue
        if line.startswith('['):
            cat=line[1:-1]
            continue
        name,keys,h,p,direct,secondary,desc=line.split('|')
        a=np.zeros(16)
        for score,group in [(1,direct),(.5,secondary)]:
            if group=='-':continue
            for key in map(int,group.split()):
                assert 1<=key<=16 and a[key-1]==0
                a[key-1]=score
        sid=f'S{len(rows)+1:02}'
        k=''.join(s for s in SENSORS if s in keys)
        assert set(k)==set(keys) and k and (a==1).any()
        rows.append(dict(Service_ID=sid,Service_Name=name,Category=cat,Required_Features=k,
             Required_History=int(h),Static_Priority=float(p),Description=desc,
             Eligibility_Rule=f'complete({k}, current + {h} preceding rows)',
             Dynamic_Priority_Rule='max_available_direct_need',Ground_Truth_Rule=f'GT_{sid}'))
        coverage.append(a)
    c=pd.DataFrame(rows).set_index('Service_ID')
    A=pd.DataFrame(coverage,index=c.index,columns=NAMES)
    F=pd.DataFrame({k:c.Required_Features.str.contains(k,regex=False).astype(int) for k in SENSORS})
    M=pd.concat([F,pd.get_dummies(c.Category,dtype=int),c[['Required_History','Static_Priority']]],axis=1)
    return c,A,F,M

def distances(c,F,mix=.5):
    assert 0<=mix<=1
    f=F.to_numpy(dtype=float)
    inter=f@f.T
    j=inter/(f.sum(1)[:,None]+f.sum(1)-inter)
    z=c.Category.to_numpy()
    S=mix*(z[:,None]==z[None,:])+(1-mix)*j
    return S,1-S

def split():
    from sklearn.model_selection import GroupShuffleSplit
    assert hashlib.sha256(FILE.read_bytes()).hexdigest()=='a370f0a00c3a04741000f0e5f8c5d48ec9192f889844a4dab8b77e22dadb4cf7'
    data=pd.read_csv(FILE,usecols=['Patient_ID','Timestamp']+sum(SENSORS.values(),[]))
    g=data.Patient_ID
    tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(data,groups=g))
    assert not set(g.iloc[tr])&set(g.iloc[te])
    assert (len(tr),len(te),g.iloc[tr].nunique(),g.iloc[te].nunique())==(3943,1057,392,98)
    return data.iloc[tr].copy(),tr,te

def eligible(df,c):
    x=df.copy()
    x.Timestamp=pd.to_datetime(x.Timestamp,errors='raise')
    assert not x.duplicated(['Patient_ID','Timestamp']).any()
    x=x.sort_values(['Patient_ID','Timestamp'])
    ok=pd.DataFrame({k:np.isfinite(x[v].to_numpy(float)).all(1) for k,v in SENSORS.items()},index=x.index)
    out={}
    for sid,r in c.iterrows():
        mask=ok[list(r.Required_Features)].all(axis=1)
        good=mask.copy()
        for lag in range(1,r.Required_History+1):
            good &= mask.groupby(x.Patient_ID).shift(lag,fill_value=False)
        out[sid]=good
    return pd.DataFrame(out).reindex(df.index).rename_axis('SourceRow')

def priority(q,A):
    """For the next stage. q has shape [records,16]. NaN means unavailable."""
    q=np.asarray(q,float)
    assert q.ndim==2 and q.shape[1]==16
    assert (np.isnan(q)|((q>=0)&(q<=1))).all()
    return np.column_stack([np.fmax.reduce(q[:,a==1],axis=1) for a in A.to_numpy()])

def needs(data,fit_rows,half=30):
    x=data.copy()
    x.Timestamp=pd.to_datetime(x.Timestamp)
    x=x.sort_values(['Patient_ID','Timestamp'])
    fit=x.index.isin(fit_rows)
    g=x.Patient_ID
    assert half>0 and fit.sum()==len(fit_rows) and x.index.is_unique
    assert not set(g[fit])&set(g[~fit])
    v=x[sum(SENSORS.values(),[])].to_numpy(float)
    assert np.isfinite(v).all()
    med=np.median(v[fit],axis=0)
    scale=np.maximum(1e-8,np.quantile(abs(v[fit]-med),.95,axis=0))
    z=(v-med)/scale
    t=(x.Timestamp-x.Timestamp.min()).dt.total_seconds().to_numpy()/86400
    def past(a):
        df=pd.DataFrame(a)
        return np.stack([df.groupby(g.to_numpy()).shift(i).values for i in range(1,6)])
    age=t[None,:]-past(t)[:,:,0]
    w=2**(-age/half)
    count=np.isfinite(age).sum(0)
    def avg(a):
        p=past(a)
        den=np.where(np.isfinite(p),w[:,:,None],0).sum(0)
        return np.nansum(p*w[:,:,None],axis=0)/np.where(den>0,den,np.nan)
    def blend(parts,weights):
        p=np.stack(parts,axis=-1)
        den=(np.isfinite(p)*weights).sum(-1)
        return np.nansum(p*weights,axis=-1)/np.where(den>0,den,np.nan)
    def clip(a):return np.clip(a,0,1)
    def group(a):return np.stack([a[:,:2].max(1),a[:,2],a[:,3]],axis=1)
    def sides(a):return clip(np.stack([group(a),group(-a)],axis=-1).reshape(len(x),6))
    now=z[:,:4]
    delta=now-avg(now)
    delta[count<3]=np.nan
    personal=clip(group(abs(delta)))
    current=sides(now)
    directional=blend([current,avg(current),sides(delta)],[.6,.2,.2])
    severity=clip(group(abs(now)))
    jumps=clip(group(abs(now-past(now)[0])))
    variation=blend([jumps,avg(jumps),personal],[.2,.6,.2])
    repeat=blend([severity,avg(severity),personal],[.2,.7,.1])
    repeat=np.minimum(repeat,np.minimum(severity,past(severity)[0]))
    def joint(a):return np.sort(a,axis=1)[:,1:2]
    multi=blend([joint(severity),avg(joint(severity)),joint(personal)],[.5,.3,.2])
    routine=1-blend([severity.max(1),avg(severity.max(1))[:,0],personal.max(1)],[.5,.3,.2])
    q=np.column_stack([directional,1-v[:,4]/100,variation,repeat,personal.max(1),multi,routine])
    Q=pd.DataFrame(q,index=x.index,columns=NAMES).reindex(data.index).rename_axis('SourceRow')
    hist=pd.DataFrame({'n_prior_capped':count,'last_gap_days':age[0],'weight_sum':np.nansum(w,0)},index=x.index)
    return Q,hist.reindex(data.index).rename_axis('SourceRow'),pd.DataFrame({'center':med[:4],'scale':scale[:4]},index=sum(SENSORS.values(),[])[:4])


def generate(data,fit_rows):
    """fit_rows are original zero-based indices of the current training partition."""
    x=data.copy()
    x.Timestamp=pd.to_datetime(x.Timestamp)
    x=x.sort_values(['Patient_ID','Timestamp'])
    fit=x.index.isin(fit_rows)
    assert fit.sum()==len(fit_rows) and x.index.is_unique
    g=x.Patient_ID
    assert not set(g[fit])&set(g[~fit])
    v=x[sum(SENSORS.values(),[])].to_numpy(float)
    assert np.isfinite(v).all(), 'Build references from clean inputs only'
    t=(x.Timestamp-x.Timestamp.min()).dt.total_seconds().to_numpy()/86400
    def lag(a,i=1):
        a=np.asarray(a,dtype=float)
        return pd.DataFrame(a).groupby(g.to_numpy()).shift(i).values.reshape(a.shape)
    def stack(a,n,start=0):
        return np.stack([lag(a,j) for j in range(start,start+n)])
    cuts={}
    def grade(key,a):
        q=np.nanquantile(a[fit],[.50,.80,.95])
        cuts[key]=q
        return np.where(np.isfinite(a),(a[:,None]>=q).sum(1),np.nan)
    mx=np.maximum
    mn=np.minimum
    def graded3(key,a):
        return np.column_stack([grade(key+k,z) for k,z in zip(['P','H','T'],[a[:,:2].max(1),a[:,2],a[:,3]])])
    def med(a):return np.median(a,axis=0)
    def second(a):return np.sort(a,axis=1)[:,1]
    bp,dp,h,temp,b=v.T
    z=(v[:,:4]-med(v[fit,:4]))/v[fit,:4].std(0)
    upper=[grade('upper'+str(i),a) for i,a in enumerate(z.T)]
    lower=[grade('lower'+str(i),-a) for i,a in enumerate(z.T)]
    up,lo=[mx(a[0],a[1]) for a in [upper,lower]]
    flags=np.column_stack([mx(up,lo),mx(upper[2],lower[2]),mx(upper[3],lower[3])])
    p,r,f=flags.T
    joint=second(flags)
    peak=flags.max(1)
    gap=t-lag(t)
    raw=abs(z-lag(z))
    jump=graded3('jump',raw)
    repeat=mn(flags,lag(flags))
    times=stack(t,3)
    dt=times-times.mean(0)
    slope=(dt[:,:,None]*stack(z,3)).sum(0)/(dt**2).sum(0)[:,None]
    spread=np.ptp(stack(z,4),axis=0)
    def dev(shift):
        ages=lag(t,shift)-stack(t,3,shift+1)
        w=2**(-ages/30)
        center=(w[:,:,None]*stack(z,3,shift+1)).sum(0)/w.sum(0)[:,None]
        return abs(lag(z,shift)-center)
    dist=dev(0)
    personal=graded3('personal',dist)
    low=grade('battery',-b)
    margin=grade('margin',-abs(b+cuts['battery'][1]))
    rows=[]
    def add(expr,val):
        rows.append((expr,val))
    for k,a in zip('PHT',flags.T):add('flag '+k,a)
    add('absolute pulse pressure deviation',grade('pulsePressure',abs(bp-dp-med((bp-dp)[fit]))))
    for k,a in [('PH',p+r),('HT',r+f),('PT',p+f)]:
        add('sum of '+k+' flags >= 1,3,5',np.digitize(a,[1,3,5]))
    add('total flags >= 2,4,7',np.digitize(flags.sum(1),[2,4,7]))
    add('elapsed days',grade('gap',gap))
    add('spread of last three time gaps',grade('interval',np.ptp(stack(gap,3),axis=0)))
    for k,a in zip(['upper P','lower P','upper H','lower H','upper T','lower T'],[up,lo,upper[2],lower[2],upper[3],lower[3]]):add(k,a)
    for k,a in zip('PHT',jump.T):add('absolute jump '+k,a)
    add('second largest jump grade',second(jump))
    for k,a in zip('PHT',repeat.T):add('min current and previous '+k,a)
    for k,a in [('PH',mn(p,r)),('PT',mn(p,f)),('HT',mn(r,f))]:add('min flags '+k,a)
    add('minimum of three flags',flags.min(1))
    add('second highest recurrence grade',second(repeat))
    for name,scores in [('absolute slope',graded3('slope',abs(slope))),('range',graded3('range',spread))]:
        for k,a in zip('PHT',scores.T):add(name+' '+k,a)
    add('range of signed slopes',grade('contrast',np.ptp(slope,axis=1)))
    add('largest median change',grade('five',med(stack(raw,5)).max(1)))
    for k,a in zip('PHT',mn(repeat,jump).T):add('min recurrence and jump '+k,a)
    add('3 minus highest flag',3-peak)
    add('gap grade 3 only for q95 or higher',np.where(gap>=cuts['gap'][2],grade('longGap',gap),0))
    add('count of flagged groups', (flags>=2).sum(1))
    for k,a in zip('PHT',personal.T):add('deviation from time-weighted mean '+k,a)
    add('largest absolute personal deviation',grade('largest',dist.max(1)))
    add('maximum decrease in personal deviation',grade('return',(dev(1)-dist).max(1)))
    add('flag count in prior five records >= 2,5,8',np.digitize((stack(flags,5,1)>=2).sum((0,2)),[2,5,8]))
    add('charge at or below 75, 50, 25 percent',np.digitize(-b,[-75,-50,-25]))
    add('low charge grade gated at 2',np.where(low>=2,low,0))
    add('proximity to low charge cutoff',margin)
    add('minimum of low charge and largest flag',mn(low,peak))
    add('remote review: 1 for peak 2, 2 for one peak 3, 3 for multiple peaks 3',np.where(peak<3,(peak==2).astype(int),np.minimum(3,1+(flags==3).sum(1))))
    add('maximum of joint jump and concurrent flags',mx(second(jump),joint))
    add('highest three-observation persistent flag',stack(flags,3).min(0).max(1))
    add('mean absolute deviation from previous five mean',grade('remote',abs(z-stack(z,5,1).mean(0)).mean(1)))
    c=catalog()[0]
    E=eligible(data,c)
    assert len(rows)==len(c)
    Y=pd.DataFrame(dict(zip(c.index,[a for _,a in rows])),index=x.index).reindex(data.index).where(E)
    assert Y.notna().equals(E) and np.isin(Y.values[E.values],[0,1,2,3]).all()
    return Y.rename_axis('SourceRow'),pd.DataFrame(cuts,index=['q50','q80','q95']).T,[s for s,_ in rows]


def network_type():
    import torch
    from torch import nn
    class ContextNCF(nn.Module):
        def __init__(self,n,meta,hp):
            super().__init__()
            e=hp['embedding']
            self.register_buffer('meta',torch.tensor(meta))
            self.user=nn.Linear(n,e)
            self.service=nn.Embedding(len(meta),e)
            self.descriptor=nn.Linear(meta.shape[1],e)
            layers=[]
            dim=2*e
            for width in map(int,hp['widths'].split('-')):
                layers.extend([nn.Linear(dim,width),nn.ReLU(),nn.Dropout(hp['dropout'])])
                dim=width
            self.mlp=nn.Sequential(*layers,nn.Linear(dim,1))
        def forward(self,x):
            u=self.user(x).unsqueeze(1).expand(-1,len(self.meta),-1)
            s=(self.service.weight+self.descriptor(self.meta)).unsqueeze(0).expand(len(x),-1,-1)
            return self.mlp(torch.cat([u,s],2)).squeeze(-1)
    
    return ContextNCF

# V18.10 final driver; no model training or tuning.
import warnings
from collections import defaultdict
from contextlib import contextmanager

METRICS=METRIC_COLS
OP_NAMES=['ALO','MFO','Local','Recovery','Accepted']
EXPECTED_HP=dict(embedding=32,widths='256-128-64',lr=.002720521304029352,batch=64,
    dropout=.2805359400628581,wd=9.749881335858078e-06,alpha=.5277798749036826,weighted=False)
DATA_DIGEST='a370f0a00c3a04741000f0e5f8c5d48ec9192f889844a4dab8b77e22dadb4cf7'
ROOT=None
FILE=None

def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def canonical(o):return json.dumps(o,sort_keys=True,ensure_ascii=True,allow_nan=False)
def fingerprint(o):return hashlib.sha256(canonical(o).encode()).hexdigest()
def json_write(p,o):
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(o,indent=2,ensure_ascii=True),encoding='utf-8')
    os.replace(tmp,p)
def npz_write(p,**a):
    tmp=p.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**a)
    os.replace(tmp,p)
def load_npz(p):
    with np.load(p,allow_pickle=False) as z:return dict(z)
def csv_write(p,df):
    tmp=p.with_suffix('.tmp');df.to_csv(tmp,index=False);os.replace(tmp,p)
def mean(a,axis=0):
    a=np.asarray(a,float);n=np.isfinite(a).sum(axis=axis)
    return np.nansum(a,axis=axis)/np.where(n>0,n,np.nan)

def unique_paths(paths):
    return list(dict.fromkeys(Path(p).resolve() for p in paths))

def project_root(args,src):
    if args.root:paths=[Path(args.root)]
    else:paths=[src,*src.parents,Path.cwd(),*list(Path.cwd().parents)[:2]]
    for p in unique_paths(paths):
        if (p/'healthcare_iot_target_dataset_5000.csv').is_file() and (p/'services.txt').is_file():
            if digest(p/'healthcare_iot_target_dataset_5000.csv')!=DATA_DIGEST:raise ValueError('Original CSV hash mismatch: '+str(p))
            return p
    raise FileNotFoundError('Set PROJECT_FOLDER to folder with original CSV and services.txt.')

def discover(args,src,root,tag):
    if args.features:features=[Path(args.features)]
    else:
        if root==Path(root.anchor):raise ValueError('Select project folder explicitly.')
        features=unique_paths([*root.rglob('features_'+tag),*src.parent.parent.rglob('features_'+tag)])
    features=[p for p in features if (p/'fold3.npz').is_file() and (p/'health.joblib').is_file()]
    if len(features)!=1:raise FileNotFoundError('Set FEATURE_FOLDER to the original V18.5 feature cache. Candidates: '+str(features))
    if args.model:models=[Path(args.model)]
    else:
        models=unique_paths([p for base in unique_paths([root,src.parent.parent])
            for p in base.rglob('network.pt') if p.parent.name.startswith('full_') and p.parent.name.endswith(tag)
            and ('results_v18_5' in p.parts or 'recovered' in p.parts)])
    if not models:raise FileNotFoundError('Set MODEL_FILE to original full network.pt or V18.6 recovered network.pt. No retraining is allowed here.')
    return features[0],models

def validate_test_inputs(d,rows):
    n=len(rows)
    assert np.array_equal(d['rows'],rows) and len(np.unique(d['patient']))==98
    for name in ['ok','static','rel','dyn','nov']:assert d[name].shape==(n,56)
    assert d['q'].shape==(n,16) and d['p'].shape==(n,)
    assert d['A'].shape==(56,16) and d['D'].shape==(56,56)
    assert d['ok'].dtype==bool and d['ok'].sum(1).min()>=10
    for key in ['static','p','q','rel','dyn','nov','A','D']:
        assert np.isfinite(d[key]).all() and (d[key]>=-1e-10).all() and (d[key]<=1+1e-10).all(),key
    assert np.allclose(d['D'],d['D'].T) and np.allclose(np.diag(d['D']),0)

def prepare_frozen(args,src,root):
    # All checks before test prediction use frozen development references only.
    import torch,sklearn,xgboost,joblib
    from sklearn.exceptions import InconsistentVersionWarning
    import platform
    tag=src.name.rsplit('_',1)[-1]
    expected=hashlib.sha256((root/'services.txt').read_bytes()+FILE.read_bytes()+str((sklearn.__version__,xgboost.__version__,'5.1')).encode()).hexdigest()[:12]
    if tag!=expected:raise ValueError(f'Feature/environment tag mismatch: {tag} != {expected}. Use your original V18.5 environment.')
    _,tr,te=split()
    c,A,F,M=catalog();meta=M.to_numpy('float32')
    dev,_=load_inputs(src)
    assert np.array_equal(tr,dev['rows']) and np.array_equal(A.to_numpy(),dev['A']) and np.array_equal(distances(c,F)[1],dev['D'])
    features,models=discover(args,src,root,tag)
    # Some earlier caches store g as object dtype. Never enable NumPy pickle.
    with np.load(features/'fold3.npz',allow_pickle=False) as f:
        part={k:f[k] for k in ('X','Y','a','b','rows','mu','sd','prob')}
    ref=load_npz(src/'refit_reference.npz')
    df=pd.read_csv(FILE)
    assert np.array_equal(part['rows'],tr) and np.array_equal(ref['rows'],tr)
    assert np.array_equal(part['a'],np.arange(len(tr))) and len(part['b'])==0
    assert np.array_equal(part['mu'],ref['mu']) and np.array_equal(part['sd'],ref['sd'])
    assert np.isfinite(part['mu']).all() and np.isfinite(part['sd']).all() and (part['sd']>0).all()
    assert np.array_equal(part['Y']>=0,dev['ok'])
    g=df.Patient_ID.to_numpy()
    assert not set(g[tr])&set(g[te])
    nv=novelty(part['Y'],g[tr])
    assert np.allclose(nv,ref['novelty'],atol=1e-12,rtol=0)
    device=('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA not available. Use the original Python 3.12 environment.')
    torch.set_num_threads(1)
    ContextNCF=network_type()
    def logits(net,x):
        with torch.inference_mode():
            return torch.cat([net(v.to(device)).cpu() for v in torch.from_numpy(x).split(128)])
    verified=[]
    for path in models:
        try:
            ck=torch.load(path,map_location='cpu',weights_only=True)
            cfg=ck['config']
            assert cfg['mode']=='full' and cfg['epochs']==66 and cfg['params'].keys()==EXPECTED_HP.keys()
            for k,v in EXPECTED_HP.items():
                assert (np.isclose(cfg['params'][k],v,rtol=1e-12,atol=0) if isinstance(v,float) else cfg['params'][k]==v),k
            assert np.isclose(cfg['mean_validation_ndcg'],.9245075537578312,rtol=0,atol=1e-8)
            assert ck['services']==list(c.index) and ck['input_dim']==part['X'].shape[1]
            assert np.array_equal(ck['state']['meta'].numpy(),meta)
            net=ContextNCF(ck['input_dim'],meta,cfg['params'])
            net.load_state_dict(ck['state']);net.eval().to(device)
            replay=logits(net,part['X']).numpy()
            err=float(np.max(abs(replay-ref['in_sample_logits'])))
            # Cross-device Float32 replay tolerance; same-device replay normally exact.
            if not np.allclose(replay,ref['in_sample_logits'],rtol=1e-5,atol=2e-5):
                raise ValueError(f'Frozen development logit replay mismatch (max abs {err:.6g})')
            verified.append((path,ck,net,err))
        except Exception as e:print('Rejected model:',path,'|',str(e),flush=True)
    if not verified:raise ValueError('No frozen model matches V18.6 refit_reference.npz. Set MODEL_FILE to the correct original/recovered model.')
    # Equivalent weights may be present in more than one file. Refuse ambiguous distinct states.
    def state_hash(ck):
        h=hashlib.sha256()
        for k,v in sorted(ck['state'].items()):h.update(k.encode());h.update(v.numpy().tobytes())
        return h.hexdigest()
    if len({state_hash(x[1]) for x in verified})!=1:raise ValueError('Multiple different matching models: specify MODEL_FILE.')
    model,ck,net,err=verified[0]
    # Only load trusted files created by the user's earlier V18.5 code.
    with warnings.catch_warnings():
        warnings.simplefilter('error',InconsistentVersionWarning)
        health=joblib.load(features/'health.joblib')
    assert health['versions']==[sklearn.__version__,xgboost.__version__]
    assert health['features']==sum(SENSORS.values(),[])[:4]
    paths=dict(dataset=FILE,catalog=root/'services.txt',model=model,features=features/'fold3.npz',
        health=features/'health.joblib',refit=src/'refit_reference.npz',development_inputs=src/'development_inputs.npz')
    hashes={k:digest(v) for k,v in paths.items()}
    auth=dict(hashes=hashes,selection=ck['config'],state_hash=state_hash(ck),inference_device=device,
        software=dict(torch=str(torch.__version__),sklearn=sklearn.__version__,xgboost=xgboost.__version__,
                      numpy=np.__version__,pandas=pd.__version__,platform=platform.platform()),
        development_rows=tr.tolist(),test_rows=te.tolist())
    print('Frozen NCF verified:',model,'| development logit max error',err,flush=True)
    print('Training patients:',len(set(g[tr])),'| Test patients:',len(set(g[te])),'| No overlap',flush=True)
    def predict_test():
        test=df.iloc[te]
        prob=health['model'].predict_proba(test[health['features']].to_numpy(float))[:,1]
        if health['kind']=='Sigmoid':
            z=np.clip(prob,1e-6,1-1e-6);prob=health['calibrator'].predict_proba(np.log(z/(1-z)).reshape(-1,1))[:,1]
        elif health['kind']=='Isotonic':prob=health['calibrator'].predict(prob)
        elif health['kind']!='None':raise ValueError('Unknown health calibrator')
        # All normalization and quantile reference values are from training patients.
        # Histories are ordered within patient; test history only uses earlier observations.
        q,h,_=needs(df,tr);q=q.iloc[te];h=h.iloc[te]
        raw=test[sum(SENSORS.values(),[])].to_numpy(float)
        z=np.column_stack([raw,q.fillna(0),q.isna().astype(float),h.fillna(0),prob])
        X=((z-part['mu'])/part['sd']).astype('float32')
        assert X.shape==(len(te),ck['input_dim']) and np.isfinite(X).all()
        rel=torch.sigmoid(logits(net,X)).numpy()
        ok=eligible(test,c).to_numpy()
        d=dict(ok=ok,static=np.tile(c.Static_Priority.to_numpy(),(len(te),1)),p=prob,q=q.fillna(0).to_numpy(),
            rel=rel,dyn=np.nan_to_num(priority(q,A)),nov=np.tile(nv,(len(te),1)),A=A.to_numpy(),D=distances(c,F)[1],
            rows=te,patient=g[te].astype(str))
        validate_test_inputs(d,te)
        return d
    return auth,predict_test,dict(paths={k:str(v) for k,v in paths.items()},replay_max_abs=err,
        risk_model=str(health['choice']),recovered=bool(ck.get('rebuilt',False)))

# Pure search worker: no grade input, no torch, no model, no dataset access.
def solve_one(d,A,D,k,seed,row,name,initial,tie,start):
    score=Ranked(d,A,D,k,tie)
    j=(METHODS+VARIANTS).index(name)
    job=dict(info=dict(K=k,Method=name),initial=initial,seed=[seed,row,k,100+min(j,7)])
    gen=make_generator(job,score)
    try:
        x=next(gen)
        while True:x=gen.send(score(x))
    except StopIteration as ret:
        best,bf,tr=ret.value
    L=score.decode(best[None,:])[0].astype('uint8')
    assert score.calls==BUDGET and tr[-1,0]==BUDGET and np.array_equal(tr[:,0],np.arange(POP,BUDGET+1,POP))
    assert np.isclose(tr[0,1],start,atol=1e-12,rtol=0) and np.all(np.diff(tr[:,1])>=0)
    assert np.isclose(score.values(L[None,:])[0],bf,atol=1e-12,rtol=0) and tr[-1,1]==bf
    ops=np.zeros(5,dtype='uint32')
    if hasattr(score,'audit'):
        ops=np.array([sum(r[n] for r in score.audit) for n in OP_NAMES],dtype='uint32')
        assert ops[:4].sum()==BUDGET-POP
    return L,tr[np.array(POINTS)//POP-1,1],len(score.cache),ops

def solve_block(task):
    d,A,D,row,k,seeds,methods,signature=task
    start_time=time.perf_counter()
    s,m=len(seeds),len(methods)
    L=np.empty((s,m,k),np.uint8);T=np.empty((s,m,len(POINTS)));U=np.empty((s,m),np.uint16)
    O=np.empty((s,m,5),np.uint32);initial_hash=np.empty(s,dtype='S16')
    for si,seed in enumerate(seeds):
        rng=np.random.default_rng([seed,row,k]);initial=rng.random((POP,56));tie=rng.permutation(56)
        initial_hash[si]=hashlib.sha256(initial.tobytes()+tie.tobytes()).hexdigest()[:16]
        start=Ranked(d,A,D,k,tie)(initial).max()
        for mi,name in enumerate(methods):
            L[si,mi],T[si,mi],U[si,mi],O[si,mi]=solve_one(d,A,D,k,seed,row,name,initial,tie,start)
    return dict(signature=np.array(signature),row=np.int64(row),k=np.int64(k),seeds=np.array(seeds),
        methods=np.array(methods),L=L,trace=T,unique=U,ops=O,initial_hash=initial_hash,
        fe=np.int64(BUDGET),seconds=np.float64(time.perf_counter()-start_time))

def block_path(out,row,k):return out/'checkpoints'/f'row_{row:05}_k{k:02}.npz'
def verify_block(z,signature,row,k,seeds,methods,d):
    assert str(z['signature'])==signature and int(z['row'])==row and int(z['k'])==k and int(z['fe'])==BUDGET
    assert np.array_equal(z['seeds'],seeds) and np.array_equal(z['methods'],methods)
    s,m=len(seeds),len(methods)
    L=z['L'];T=z['trace']
    assert L.shape==(s,m,k) and T.shape==(s,m,len(POINTS)) and z['unique'].shape==(s,m) and z['ops'].shape==(s,m,5)
    assert np.issubdtype(L.dtype,np.integer) and (L>=0).all() and (L<56).all() and d['ok'][0,L].all()
    assert (np.diff(np.sort(L,axis=-1),axis=-1)>0).all() and np.isfinite(T).all() and (np.diff(T,axis=-1)>=0).all()
    assert np.allclose(T[:,:,0],T[:,:1,0],atol=1e-12,rtol=0)
    assert (z['unique']>=1).all() and (z['unique']<=BUDGET).all()
    assert z['initial_hash'].shape==(s,) and np.all(np.char.str_len(z['initial_hash'])==16)
    for i,name in enumerate(methods):
        if name=='ALO-MFO' or name in VARIANTS:assert (z['ops'][:,i,:4].sum(1)==BUDGET-POP).all()
        else:assert not z['ops'][:,i].any()

@contextmanager
def lock_output(out):
    path=out/'RUNNING.lock'
    try:fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:raise RuntimeError(f'{path} exists. Confirm no experiment is running before manually removing this lock after an abrupt shutdown.')
    with os.fdopen(fd,'w') as f:f.write(str(os.getpid()))
    try:yield
    finally:path.unlink(missing_ok=True)

def stopped():
    p=os.environ.get('V1810_STOP_FILE')
    return bool(p and Path(p).exists())

def search(data,ids,ks,seeds,methods,out,signature,workers):
    total=len(ids)*len(ks);done=0;pending=[]
    (out/'checkpoints').mkdir(exist_ok=True)
    # Verify existing units. Invalid archives must not silently be mixed or replaced.
    for h in ids:
        row=int(data['rows'][h]);d={k:data[k][h:h+1] for k in KEYS}
        for k in ks:
            p=block_path(out,row,k)
            if p.exists():
                verify_block(load_npz(p),signature,row,k,seeds,methods,d);done+=1
            else:pending.append((h,k))
    print(f'Resumed {done}/{total} complete blocks | {total*len(seeds)*len(methods):,} searches | population {POP} | FE {BUDGET}',flush=True)
    if not pending:return True
    start=time.perf_counter();initial_done=done
    # Bound in-flight work to four independent blocks by default.
    it=iter(pending);active={}
    def submit(pool):
        if stopped():return
        pair=next(it,None)
        if pair is None:return
        h,k=pair;row=int(data['rows'][h]);d={key:data[key][h:h+1] for key in KEYS}
        f=pool.submit(solve_block,(d,data['A'],data['D'],row,k,seeds,methods,signature))
        active[f]=(h,k,d)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        for _ in range(workers):submit(pool)
        while active:
            ready,_=concurrent.futures.wait(active,timeout=1,return_when=concurrent.futures.FIRST_COMPLETED)
            for future in ready:
                h,k,d=active.pop(future);row=int(data['rows'][h])
                z=future.result();verify_block(z,signature,row,k,seeds,methods,d)
                npz_write(block_path(out,row,k),**z)
                done+=1;elapsed=time.perf_counter()-start
                rate=(done-initial_done)/max(elapsed,1e-9)
                eta=(total-done)/max(rate,1e-9)/3600
                if done-initial_done<=workers or done%10==0 or done==total:
                    print(f'Blocks {done}/{total} | {100*done/total:.2f}% | row {row} K={k} | session ETA {eta:.2f} h (rough)',flush=True)
                json_write(out/'progress.json',dict(CompletedBlocks=done,TotalBlocks=total,CompletedSearches=done*len(seeds)*len(methods),
                    SessionSeconds=elapsed,SessionETA_hours=eta))
                submit(pool)
    if done<total:
        print('Stopped safely. Rerun with unchanged configuration to resume.',flush=True)
        return False
    return True

def holm(p):
    p=np.asarray(p,float);ix=np.argsort(p);out=np.empty(len(p))
    out[ix]=np.minimum(1,np.maximum.accumulate(p[ix]*(len(p)-np.arange(len(p)))))
    return out

def infer_statistics(patient,out):
    from scipy.stats import friedmanchisquare,wilcoxon,rankdata
    omnibus=[];pairs=[]
    for metric in ('Fitness','NDCG'):
        mat=patient[patient.Method.isin(METHODS)].pivot(index='Patient',columns='Method',values=metric)[METHODS].dropna()
        assert len(mat)>1
        z=mat.to_numpy()
        if np.all(np.ptp(z,axis=1)==0):stat,p=0.,1.
        else:stat,p=friedmanchisquare(*z.T)
        omnibus.append(dict(Metric=metric,Patients=len(mat),Friedman=stat,P=p,KendallW=stat/(len(mat)*(len(METHODS)-1))))
        for j,name in enumerate(METHODS[:-1]):
            delta=mat['ALO-MFO'].to_numpy()-mat[name].to_numpy()
            # Round numerical noise at the same tolerance as the engineering parity gate.
            delta[np.abs(delta)<=1e-12]=0
            nonzero=delta[delta!=0]
            if len(nonzero):
                w=wilcoxon(delta,zero_method='wilcox',alternative='two-sided',method='auto')
                ranks=rankdata(abs(nonzero))
                rbc=float(np.sum(ranks*np.sign(nonzero))/ranks.sum())
                stat,p=float(w.statistic),float(w.pvalue)
            else:stat,p,rbc=0.,1.,0.
            rng=np.random.default_rng([42,0 if metric=='Fitness' else 1,j])
            boot=delta[rng.integers(len(delta),size=(10000,len(delta)))].mean(1)
            lo,hi=np.quantile(boot,[.025,.975])
            pairs.append(dict(Metric=metric,ComparedWith=name,Patients=len(delta),MeanDifference=delta.mean(),
                MedianDifference=np.median(delta),CI95Low=lo,CI95High=hi,RankBiserial=rbc,
                Wins=int((delta>0).sum()),Ties=int((delta==0).sum()),Losses=int((delta<0).sum()),
                Wilcoxon=stat,P=p))
    om=pd.DataFrame(omnibus);pa=pd.DataFrame(pairs)
    om['HolmP']=holm(om.P);pa['HolmP']=holm(pa.P)
    pa['Significant']=pa.HolmP<.05
    csv_write(out/'friedman.csv',om);csv_write(out/'wilcoxon_holm.csv',pa)

def report(data,Y,ids,ks,seeds,methods,out,signature,mode):
    # This is the first point at which the final reference grades are used.
    records=[];convergence=[];oracles=[];ops=[]
    seed_sum=defaultdict(lambda:np.zeros((len(seeds),len(methods),len(METRICS))))
    seed_count=defaultdict(lambda:np.zeros((len(seeds),len(methods),len(METRICS)),dtype=np.int32))
    A,D=data['A'],data['D']
    assert np.array_equal(data['ok'],Y>=0) and np.isin(Y,[-1,0,1,2,3]).all()
    for h in ids:
        row=int(data['rows'][h]);patient=str(data['patient'][h]);d={key:data[key][h:h+1] for key in KEYS}
        y=Y[h:h+1];top=np.argsort(-np.where(d['ok'],d['rel'],-np.inf),axis=1,kind='stable')
        for k in ks:
            z=load_npz(block_path(out,row,k));verify_block(z,signature,row,k,seeds,methods,d)
            n=len(seeds)*len(methods);L=z['L'].reshape(n,k)
            dd={key:np.repeat(v,n,axis=0) for key,v in d.items()}
            a=pd.concat([evaluate(L,dd,A,D),external(L,np.repeat(y,n,axis=0))],axis=1)[METRICS].to_numpy()
            a=a.reshape(len(seeds),len(methods),len(METRICS))
            assert np.allclose(a[:,:,METRICS.index('Fitness')],z['trace'][:,:,-1],atol=1e-12,rtol=0)
            smean=mean(a,axis=0)
            seed_sum[patient,k]+=np.nan_to_num(a)
            seed_count[patient,k]+=np.isfinite(a)
            info=dict(Row=row,Patient=patient,K=k)
            for i,name in enumerate(methods):
                records.append(dict(**info,Method=name,**dict(zip(METRICS,smean[i])),MeanUnique=float(z['unique'][:,i].mean())))
                for j,fe in enumerate(POINTS):
                    convergence.append(dict(**info,Method=name,FE=fe,BestFitness=float(z['trace'][:,i,j].mean())))
                if name=='ALO-MFO' or name in VARIANTS:
                    ops.append(dict(**info,Method=name,**dict(zip(OP_NAMES,z['ops'][:,i].mean(0)))))
            if k<=2:
                score=Ranked(d,A,D,k,np.arange(56))
                exact=score.values(np.array(list(itertools.permutations(score.ids,k)))).max()
                for i,name in enumerate(methods):
                    b=z['trace'][:,i,-1]
                    assert (b<=exact+1e-12).all()
                    oracles.append(dict(**info,Method=name,OptimalFitness=exact,MeanGap=np.maximum(0,exact-b).mean(),HitRate=(abs(exact-b)<=1e-12).mean()))
            # Deterministic controls are descriptive, not counted as optimizers or stochastic runs.
            for name,lst in [('NCF',top[:,:k]),('Greedy',greedy(d,A,D,k))]:
                values=pd.concat([evaluate(lst,d,A,D),external(lst,y)],axis=1).iloc[0].to_dict()
                records.append(dict(**info,Method=name,**values,MeanUnique=np.nan))
    r=pd.DataFrame(records)
    assert not r.duplicated(['Row','K','Method']).any()
    assert len(r)==len(ids)*len(ks)*(len(methods)+2)
    # First seeds within row, then rows within patient, then patients. Equal K weighting overall.
    pb=r.groupby(['Patient','Method','K'],as_index=False)[METRICS+['MeanUnique']].mean()
    byk=pb.groupby(['Method','K'],as_index=False)[METRICS+['MeanUnique']].mean()
    counts=pb.groupby(['Method','K'])[METRICS].count().reset_index().rename(columns={k:k+'_ValidPatients' for k in METRICS})
    byk=byk.merge(counts,on=['Method','K'],validate='one_to_one')
    patient=pb.groupby(['Patient','Method'],as_index=False)[METRICS+['MeanUnique']].mean()
    overall=patient.groupby('Method',as_index=False)[METRICS+['MeanUnique']].mean().sort_values('Fitness',ascending=False)
    overview=overall[overall.Method.isin(methods)].copy()
    overview['SearchRuns']=len(ids)*len(ks)*len(seeds)
    overview['LogicalFE']=overview.SearchRuns*BUDGET
    cv=pd.DataFrame(convergence).groupby(['Patient','Method','K','FE'],as_index=False).BestFitness.mean()
    cv=cv.groupby(['Method','K','FE'],as_index=False).BestFitness.mean()
    # Mean per-seed result after patient macro averaging, for transparency about seed variability.
    accum=defaultdict(list)
    for (patient_id,k),s in seed_sum.items():
        cnt=seed_count[patient_id,k]
        accum[k].append(s/np.where(cnt>0,cnt,np.nan))
    seedrows=[]
    for k,values in accum.items():
        a=mean(np.stack(values),axis=0)
        for i,seed in enumerate(seeds):
            for j,name in enumerate(methods):
                seedrows.append(dict(K=k,Seed=seed,Method=name,**dict(zip(METRICS,a[i,j]))))
    byseed=pd.DataFrame(seedrows)
    tables={'by_record':r,'patient_by_k':pb,'patient_overall':patient,'by_k':byk,'overview':overview,
            'comparison':overall,'convergence':cv,'seed_by_k':byseed,
            'seed_summary':byseed.groupby(['Seed','Method'],as_index=False)[METRICS].mean()}
    for name,rows,cols in [('oracle',oracles,['OptimalFitness','MeanGap','HitRate']),('operator_totals',ops,OP_NAMES)]:
        if rows:
            tables[name]=pd.DataFrame(rows).groupby(['Patient','Method','K'],as_index=False)[cols].mean().groupby(['Method','K'],as_index=False)[cols].mean()
    for name,table in tables.items():csv_write(out/(name+'.csv'),table)
    # Confirmatory tests are restricted to the eight algorithms, full held-out cohort.
    if mode=='full':infer_statistics(patient,out)
    elif mode=='ablation':
        csv_write(out/'ablation.csv',overview)
    # Graphs are based on the same patient-macro estimates as CSVs.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for metrics,name in [(('Precision','Recall','F1','NDCG','Novelty','Diversity'),'ranking_metrics'),(('Fitness','Relevance','Diversity','Novelty','Priority','Coverage'),'objectives')]:
        fig,axes=plt.subplots(2,3,figsize=(14,8))
        for ax,metric in zip(axes.ravel(),metrics):
            for label in methods:
                t=byk[byk.Method==label]
                ax.plot(t.K,t[metric],marker='o',ms=2,label=label,lw=2.4 if label=='ALO-MFO' else 1)
            ax.set(xlabel='K',ylabel=metric,xticks=ks);ax.grid(alpha=.2)
        handles,labels=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='lower center',ncol=4,fontsize=9)
        fig.suptitle('Held-out experiment' if mode=='full' else 'Development only')
        fig.tight_layout(rect=(0,.08,1,.95));fig.savefig(out/(name+'.png'),dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    for label,t in cv.groupby('Method'):
        v=t.groupby('FE').BestFitness.mean()
        ax.plot(v.index,v.values,marker='o',label=label,lw=2.4 if label=='ALO-MFO' else 1)
    ax.set(xlabel='Logical fitness evaluations',ylabel='Mean best-so-far fitness');ax.grid(alpha=.2);ax.legend(ncol=2)
    fig.tight_layout();fig.savefig(out/'convergence.png',dpi=160);plt.close(fig)
    print(('HELD-OUT FINAL' if mode=='full' else 'DEVELOPMENT ONLY')+' | patient-macro means',flush=True)
    print(overall[['Method','Fitness','NDCG','Precision','Recall','F1','Novelty','Diversity']].round(6).to_string(index=False),flush=True)

def main():
    global ROOT,FILE
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['smoke','full','ablation'],default='smoke')
    parser.add_argument('--src');parser.add_argument('--root');parser.add_argument('--features');parser.add_argument('--model');parser.add_argument('--output')
    parser.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    if not 1<=args.workers<=min(16,os.cpu_count() or 1):raise ValueError('Invalid worker count.')
    checks6();validate_walk()
    src=locate_inputs(args.src)
    if not src.is_dir():raise FileNotFoundError(src)
    code=digest(Path(__file__));base=Path(args.output).resolve() if args.output else Path.cwd()/'results_v18_10'
    if args.mode=='full':
        ROOT=project_root(args,src);FILE=ROOT/'healthcare_iot_target_dataset_5000.csv'
        auth,build,provenance=prepare_frozen(args,src,ROOT)
        ids=list(range(1057));ks=list(range(1,11));seeds=list(range(42,72));methods=list(METHODS)
    else:
        data,Y=load_inputs(src)
        auth=dict(hashes={x:digest(src/x) for x in ('development_inputs.npz','development_grades.npz')})
        provenance=dict(source=str(src));ids=sample7(data,1 if args.mode=='smoke' else 5)
        ks=[1,2,10] if args.mode=='smoke' else list(range(1,11))
        seeds=[42] if args.mode=='smoke' else [42,43,44]
        methods=list(METHODS) if args.mode=='smoke' else ['ALO-MFO']+VARIANTS
    import scipy
    cfg=dict(version='18.10',mode=args.mode,code_sha256=code,inputs=auth,ks=ks,seeds=seeds,methods=methods,
        population=POP,FE=BUDGET,checkpoints=POINTS,python=sys.version,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
        rows=auth['test_rows'] if args.mode=='full' else [int(data['rows'][h]) for h in ids],
        endpoints=['Fitness','NDCG'],aggregation='seeds within row; rows within patient; equal patients and K')
    signature=fingerprint(cfg)
    out=base/src.name/(args.mode+'_'+signature[:16]);out.mkdir(parents=True,exist_ok=True)
    print('Output:',out,'| workers',args.workers,flush=True)
    with lock_output(out):
        if (out/'config.json').exists():
            assert json.loads((out/'config.json').read_text(encoding='utf-8'))==cfg
        else:json_write(out/'config.json',cfg)
        json_write(out/'provenance.json',provenance)
        if args.mode=='full':
            p=out/'test_inputs.npz';m=out/'test_inputs_manifest.json'
            if p.exists() and m.exists():
                manifest=json.loads(m.read_text());assert manifest==dict(signature=signature,sha256=digest(p))
                data=load_npz(p);validate_test_inputs(data,np.array(auth['test_rows']))
                print('Loaded frozen test features (no grades).',flush=True)
            elif p.exists() or m.exists():
                raise RuntimeError('Incomplete test input checkpoint. Remove only the incomplete test input NPZ/manifest pair if no searches have started.')
            else:
                data=build();npz_write(p,**data);json_write(m,dict(signature=signature,sha256=digest(p)))
                print('Saved frozen test features (no grades).',flush=True)
            # Release neural model and health inference references before CPU work.
            del build
        if not search(data,ids,ks,seeds,methods,out,signature,args.workers):raise SystemExit(130)
        if args.mode=='full':
            tr=np.array(auth['development_rows']);te=np.array(auth['test_rows'])
            # Do not evaluate or tune on the test label matrix until every search is complete.
            labels,_,_=generate(pd.read_csv(FILE),tr)
            Y=labels.iloc[te].fillna(-1).to_numpy('float32')
            assert np.array_equal(data['ok'],Y>=0)
            gpath=out/'test_grades.npz'
            if gpath.exists():
                prev=load_npz(gpath);assert np.array_equal(prev['rows'],te) and np.array_equal(prev['Y'],Y)
            else:npz_write(gpath,rows=te,Y=Y)
        report(data,Y,ids,ks,seeds,methods,out,signature,args.mode)
        json_write(out/'COMPLETE.json',dict(mode=args.mode,signature=signature,blocks=len(ids)*len(ks),
            searches=len(ids)*len(ks)*len(seeds)*len(methods),clinical_validation=False))
    print('V18.10',args.mode,'completed:',out,flush=True)

if __name__=='__main__':main()
