import numpy as np
from itertools import product
from functools import lru_cache
D=10; L=50; H=61; X0=55; GRID=np.arange(L,H); GAMMA=.9; ALPHA=.025
P=np.linspace(.51,.69,D)
UP=np.linspace(.10,.15,D); DOWN=-np.linspace(.07,.10,D)
ACTIONS=np.array([[2]*D,[5]*D,[0]*5+[8]*5,[8]*5+[0]*5],dtype=float)
NAMES=['Balanced-20','Balanced-50','Growth-B-40','Growth-A-40']
BUDGET=ACTIONS.sum(axis=1)
assert np.min(BUDGET)<=L
assert np.all(np.diff(P)>0)
PROBS=np.array([np.prod(np.where(bits,P,1-P)) for bits in product([0,1],repeat=D)])
RET=np.array([np.where(bits,UP,DOWN) for bits in product([0,1],repeat=D)])
assert np.isclose(PROBS.sum(),1)
@lru_cache(None)
def model():
    n=len(GRID); m=len(ACTIONS)
    R=np.zeros((n,m)); T=np.zeros((n,m,n))
    for i,x in enumerate(GRID):
      for a,alloc in enumerate(ACTIONS):
        if BUDGET[a]>x: continue
        y=x+RET@alloc
        R[i,a]=np.dot(PROBS,1-np.exp(-ALPHA*y))
        nxt=np.floor(y).astype(int)
        mask=(y>=L)&(y<H)
        np.add.at(T[i,a],nxt[mask]-L,PROBS[mask])
    return R,T

def valid(i):return np.flatnonzero(BUDGET<=GRID[i])
def greedy(v,old=None):
    r,t=model(); q=r+GAMMA*np.einsum('ijk,k->ij',t,v)
    pol=np.zeros(len(GRID),dtype=int)
    for i in range(len(GRID)):
      allowed=valid(i); mx=np.max(q[i,allowed]); candidates=allowed[np.isclose(q[i,allowed],mx,rtol=0,atol=1e-11)]
      pol[i]=old[i] if old is not None and old[i] in candidates else candidates[0]
    return pol

def evaluate(pol):
    r,t=model(); n=len(GRID)
    if pol.ndim==1:
      p=np.zeros((n,len(ACTIONS)));p[np.arange(n),pol]=1
    else:p=pol
    rr=(r*p).sum(axis=1);tt=np.einsum('ia,iaj->ij',p,t)
    return np.linalg.solve(np.eye(n)-GAMMA*tt,rr)

def simulate(start,first,policy,rng):
    x=int(start);a=int(first); hist=[]
    while True:
      bits=rng.random(D)<P
      y=x+np.dot(ACTIONS[a],np.where(bits,UP,DOWN))
      reward=1-np.exp(-ALPHA*y)
      hist.append((x,a,reward))
      if y<L or y>=H:return hist,'Low' if y<L else 'High'
      x=int(np.floor(y))
      a=int(rng.choice(len(ACTIONS),p=policy[x-L]))
      if len(hist)>100000:raise RuntimeError('Episode unexpectedly long')

def tradeoff():
    means=ACTIONS@(P*UP+(1-P)*DOWN)
    vars_=(ACTIONS**2)@(P*(1-P)*(UP-DOWN)**2)
    return means,vars_
