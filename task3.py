import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from market import *
BUDGET_EP=12000; CHECK=[0,100,500,2000,6000,12000]

def probs(g,eps=None):
 n=len(GRID);p=np.zeros((n,len(ACTIONS)))
 for i in range(n):
  av=valid(i)
  if eps is None:p[i,g[i]]=1
  else:p[i,av]=eps/len(av);p[i,g[i]]+=1-eps
 return p

def run_method(kind,eps,seed):
 rng=np.random.default_rng(seed);counts=np.zeros((len(GRID),len(ACTIONS)),dtype=int);q=np.zeros_like(counts,dtype=float)
 g=np.zeros(len(GRID),dtype=int);pi=probs(g,eps)
 results=[];firstlast=[]
 def checkpoint(n):
  value=evaluate(pi)[X0-L];results.append((n,value));firstlast.append(NAMES[g[X0-L]])
 checkpoint(0)
 feasible=[(i,a) for i in range(len(GRID)) for a in valid(i)]
 for episode in range(1,BUDGET_EP+1):
  if kind=='ES':
   i,a=feasible[rng.integers(len(feasible))];start=GRID[i]
  else:
   start=X0;a=rng.choice(len(ACTIONS),p=pi[X0-L])
  hist,_=simulate(start,a,pi,rng)
  ret=0.;returns=[]
  for x,act,reward in reversed(hist):
   ret=reward+GAMMA*ret;returns.append(ret)
  returns=returns[::-1];seen=set();visited=set()
  for (x,act,_),G in zip(hist,returns):
   key=(x,act)
   if key in seen:continue
   seen.add(key);i=x-L;counts[i,act]+=1;q[i,act]+=(G-q[i,act])/counts[i,act];visited.add(i)
  for i in visited:
   av=valid(i);g[i]=av[np.argmax(q[i,av])]
   pi[i]=0
   if eps is None:pi[i,g[i]]=1
   else:pi[i,av]=eps/len(av);pi[i,g[i]]+=1-eps
  if episode in CHECK:checkpoint(episode)
 return pi,np.array(results),firstlast,g

def test(pi,seed,n=3000):
 rng=np.random.default_rng(seed);exits=[];lengths=[]
 for _ in range(n):
  a=rng.choice(len(ACTIONS),p=pi[X0-L]);hist,end=simulate(X0,a,pi,rng);exits.append(end);lengths.append(len(hist))
 return np.mean(np.array(exits)=='Low'),np.mean(np.array(exits)=='High'),np.mean(lengths)

def run():
 bench=np.load('task2_results.npz')['value'][X0-L]
 methods=[('Exploring starts',None,301),('epsilon=0.1',.1,302),('epsilon=0.3',.3,303)]
 saved={}
 plt.figure(figsize=(6,3.5))
 for name,eps,seed in methods:
  pi,values,actions,g=run_method('ES' if eps is None else 'EPS',eps,seed)
  plt.plot(values[:,0],bench-values[:,1],marker='o',label=name)
  saved[name]=(pi,values,actions)
  print(name,'gap first/last',bench-values[0,1],bench-values[-1,1],'greedy x0 first/last',actions[0],actions[-1])
 plt.xlabel('Training episodes');plt.ylabel('Optimality gap at x0');plt.legend(fontsize=8);plt.tight_layout();plt.savefig('figure3.png',dpi=220);plt.close()
 for name in ['Exploring starts','epsilon=0.1']:
  print('Table2',name,'low high mean weeks',test(saved[name][0],444,3000))
 np.savez('task3_results.npz',**{'values_'+str(i):v[1] for i,v in enumerate(saved.values())})
if __name__=='__main__':run()
