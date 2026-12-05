import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from market import *
def run():
 r,t=model();v=np.zeros(len(GRID));trace=[v[X0-L]];tol=1e-10
 for k in range(10000):
  q=r+GAMMA*np.einsum('ijk,k->ij',t,v)
  new=np.array([q[i,valid(i)].max() for i in range(len(GRID))]);trace.append(new[X0-L]);delta=np.max(abs(new-v));v=new
  if delta<=tol:break
 pol=greedy(v)
 plt.figure(figsize=(6,3.5));plt.plot(range(len(trace)),trace);plt.xlabel('Value-iteration sweep k');plt.ylabel('v_k(x0)');plt.tight_layout();plt.savefig('figure1.png',dpi=220);plt.close()
 print('Task1 sweeps',k+1,'delta',delta,'value',v[X0-L],'action',NAMES[pol[X0-L]])
 np.savez('task1_results.npz',value=v,policy=pol,trace=trace)
 return v,pol
if __name__=='__main__':run()
