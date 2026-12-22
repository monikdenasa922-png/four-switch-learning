"""Tiny conditional Transformer for the four-switch task. CPU, NumPy only."""
import os
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[var] = '1'

from itertools import combinations
import numpy as np
from reference import RULES, PROBES, PAIRS, BUDGET, pattern, light, split, optimal, fixed_count

D = 24
T = 10
P = 4
VOCAB = 19
MASK = np.triu(np.full((T-P, T), -1e8, np.float32), k=P+1)
PLANS = tuple(combinations(PROBES, BUDGET))
FIXED = max(PLANS, key=fixed_count)

def canonical(qs):
    return tuple(q for q in PROBES if q in qs)

def adaptive(r):
    # Only the external oracle has access to the hidden rule, one light at a time.
    pool, rest, qs = RULES, PROBES, []
    for k in (4,3,2,1):
        a = optimal(pool, rest, k)[1] or rest[0]
        qs.append(a)
        pool = split(pool, a, light(r, a))
        rest = tuple(b for b in rest if b != a)
    return canonical(qs)

def partition():
    forced = {FIXED} | {adaptive(r) for r in RULES}
    remaining = [p for p in PLANS if p not in forced]
    rng = np.random.default_rng(771)
    forced.update(remaining[i] for i in rng.permutation(len(remaining))[:14-len(forced)])
    return (tuple(p for p in PLANS if p not in forced),
            tuple(p for p in PLANS if p in forced))

TRAIN, TEST = partition()
assert len(TRAIN)==56 and len(TEST)==14 and not set(TRAIN).intersection(TEST)
assert FIXED in TEST and all(adaptive(r) in TEST for r in RULES)

def encode(plan, lamps):
    return [2*PROBES.index(q)+v for q, v in zip(plan, lamps)] + [16]

def examples(cases):
    x = np.array([encode(plan,pattern(r,plan)) for plan,r in cases], dtype=np.int64)
    y = np.array([pattern(r,PAIRS) for _,r in cases], dtype=np.int64)
    return x,y

def init(seed, dtype=np.float32):
    rng=np.random.default_rng(seed)
    def w(a,b,scale=None):
        return (rng.normal(size=(a,b))*(scale or a**-.5)).astype(dtype)
    return dict(E=w(VOCAB,D,.22),P=w(T,D,.15),Q=w(D,D),K=w(D,D),V=w(D,D),
                O=w(D,D,.07),A=w(D,2*D),B=w(2*D,D,.07),Y=w(D,2))

def norm(x):
    s = (np.mean(x*x, axis=-1, keepdims=True)+1e-5)**-.5
    return x*s,s

def dn(g, z, s):
    return (g-z*np.mean(z*g, axis=-1, keepdims=True))*s

def softmax(v):
    z = np.exp(v-v.max(axis=-1,keepdims=True))
    return z/z.sum(axis=-1,keepdims=True)

def mm(x,y):
    return x.reshape(-1,x.shape[-1]).T @ y.reshape(-1,y.shape[-1])

def tr(x):
    return x.swapaxes(1,2)

def model(w, tokens, target=None):
    # Four probe tokens are visible to all answer positions. At position j the
    # decoder sees only earlier answer bits. Prefix states need no output logits.
    n=tokens.shape[1]
    h=w['E'][tokens]+w['P'][:n]
    a,sa=norm(h)
    q=a[:,P:]@w['Q']
    k=a@w['K']
    v=a@w['V']
    att=softmax((q@tr(k))*(D**-.5)+MASK[:n-P,:n])
    ctx=att@v
    h1=h[:,P:]+ctx@w['O']
    z,sz=norm(h1)
    hidden=np.tanh(z@w['A'])
    h2=h1+hidden@w['B']
    f,sf=norm(h2)
    logits=f@w['Y']
    if target is None:
        return logits
    # Cross-entropy only on the six unknown bits, with teacher forcing.
    ids=np.arange(target.size)
    pred=softmax(logits).reshape(-1,2)
    loss=-np.log(pred[ids,target.ravel()]+1e-30).mean()
    pred[ids,target.ravel()]-=1.
    g=pred.reshape(logits.shape)/target.size
    dw={'Y':mm(f,g)}
    gh=dn(g@w['Y'].T,f,sf)
    dw['B']=mm(hidden,gh)
    gu=(gh@w['B'].T)*(1-hidden*hidden)
    dw['A']=mm(z,gu)
    gh=gh+dn(gu@w['A'].T,z,sz)
    dw['O']=mm(ctx,gh)
    gc=gh@w['O'].T
    gv=tr(att)@gc
    gp=gc@tr(v)
    gs=att*(gp-(gp*att).sum(axis=-1,keepdims=True))*(D**-.5)
    gq,gk=gs@k,tr(gs)@q
    dw['Q']=mm(a[:,P:],gq)
    dw['K']=mm(a,gk)
    dw['V']=mm(a,gv)
    ga=gk@w['K'].T+gv@w['V'].T
    ga[:,P:]+=gq@w['Q'].T
    gx=dn(ga,a,sa)
    gx[:,P:]+=gh
    dw['P']=gx.sum(axis=0)
    dw['E']=np.zeros_like(w['E'])
    np.add.at(dw['E'],tokens.ravel(),gx.reshape(-1,D))
    return float(loss),dw

def greedy(w,x):
    # No answer bits are supplied here.
    tokens=x.copy()
    for step in range(6):
        next_bit=model(w,tokens)[:,-1].argmax(axis=-1)
        tokens=np.concatenate((tokens,17+next_bit[:,None]),axis=1)
    return tokens[:,-6:]-17

def train(seed,rules,steps,cases=None):
    w=init(seed)
    rng=np.random.default_rng(seed+1000)
    x,y=examples(cases if cases is not None else [(p,r) for p in TRAIN for r in rules])
    seq=np.concatenate((x,17+y[:,:-1]),axis=1)
    m={k:np.zeros_like(v) for k,v in w.items()}
    v={k:np.zeros_like(a) for k,a in w.items()}
    log=[]
    for t in range(1,steps+1):
        ix=rng.integers(0,len(x),size=48)
        loss,dw=model(w,seq[ix],y[ix])
        if not np.isfinite(loss):
            raise FloatingPointError('Nonfinite loss')
        lr=.004*min(1.,t/40.)*(.15+.85*min(1.,(steps-t)/(.3*steps)))
        alpha=lr*((1-.999**t)**.5)/(1-.9**t)
        for key in w:
            m[key]=.9*m[key]+.1*dw[key]
            v[key]=.999*v[key]+.001*dw[key]**2
            w[key]-=alpha*m[key]/(np.sqrt(v[key])+1e-8)
        if t==1 or t%100==0 or t==steps:
            log.append(dict(step=t,batch_ce=round(loss,6)))
    return w,log

def bits(nums):
    return ''.join(str(int(v)) for v in nums)

def check():
    # Random directional derivative checks for all nine parameter matrices.
    w=init(59,np.float64)
    x,y=examples([(TRAIN[i],RULES[i]) for i in range(5)])
    seq=np.concatenate((x,17+y[:,:-1]),axis=1)
    _,grad=model(w,seq,y)
    rng=np.random.default_rng(123)
    for key in w:
        vec=rng.normal(size=w[key].shape)
        vec/=np.linalg.norm(vec)
        eps=1e-5
        hi=model(dict(w,**{key:w[key]+eps*vec}),seq,y)[0]
        lo=model(dict(w,**{key:w[key]-eps*vec}),seq,y)[0]
        np.testing.assert_allclose((hi-lo)/(2*eps),np.sum(grad[key]*vec),rtol=2e-5,atol=1e-8)
    logits=model(w,seq)
    for i in range(6):
        np.testing.assert_allclose(logits[:,i],model(w,seq[:,:P+1+i])[:,-1],atol=1e-8)
    assert len(set(pattern(r,PAIRS) for r in RULES))==12
    print('PASS: gradients, causal prefixes, split integrity, unique outputs.')


STEPS=200
LR=.001
def cases(plans,rules):
    return [(p,r) for p in plans for r in rules]

def packed(rules):
    x,y=examples(cases(TRAIN,rules))
    return np.concatenate([x,17+y[:,:-1]],axis=1),y

def update(w0,new,old,seed,mode):
    # Every arm gets exactly the same first 24 novel rows in each step.
    # The extra 24 rows use separate draws to preserve pairing across arms.
    w={k:a.copy() for k,a in w0.items()}
    m={k:np.zeros_like(x) for k,x in w.items()}
    v={k:np.zeros_like(x) for k,x in w.items()}
    common=np.random.default_rng(seed).integers(len(new[0]),size=(STEPS,24))
    other=new if mode=='new48' else old
    extras=np.random.default_rng(seed+1).integers(len(other[0]),size=(STEPS,24))
    for step,(ix,jx) in enumerate(zip(common,extras),1):
        x,y=new[0][ix],new[1][ix]
        if mode!='new24':
            x=np.concatenate([x,other[0][jx]])
            y=np.concatenate([y,other[1][jx]])
        loss,dw=model(w,x,y)
        if not np.isfinite(loss):
            raise FloatingPointError('Nonfinite loss')
        alpha=LR*((1-.999**step)**.5)/(1-.9**step)
        for key in w:
            m[key]=.9*m[key]+.1*dw[key]
            v[key]=.999*v[key]+.001*dw[key]**2
            w[key]-=alpha*m[key]/(np.sqrt(v[key])+1e-8)
    return w
