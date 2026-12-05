import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from market import *
def run():
 pol=np.zeros(len(GRID),dtype=int); traces=[];policies=[]
 for j in range(100):
  v=evaluate(pol);traces.append(v[X0-L]);policies.append(pol.copy());new=greedy(v,pol)
  if np.array_equal(new,pol):break
  pol=new
 plt.figure(figsize=(6,3.5));plt.plot(range(len(traces)),traces,marker='o');plt.xlabel('Policy iteration round j');plt.ylabel('v_pi_j(x0)');plt.tight_layout();plt.savefig('figure2.png',dpi=220);plt.close()
 print('Task2 rounds',len(traces),'value',v[X0-L],'action',NAMES[pol[X0-L]])
 for j,p in enumerate(policies):print('round',j,'wealth 50,55,60',*[NAMES[p[x-L]] for x in [50,55,60]])
 np.savez('task2_results.npz',value=v,policy=pol,trace=traces,policies=policies)
 return v,pol
if __name__=='__main__':run()
