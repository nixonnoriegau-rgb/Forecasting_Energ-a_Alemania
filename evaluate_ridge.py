from src.data import load
from src.probabilistic import ridge_intervals
import pandas as pd,numpy as np,sys
from pathlib import Path
R=Path(__file__).parent/'results'; y,_=load(sys.argv[1]); a=y.to_numpy()/1e6; rows=[]
for i in range(len(a)-12,len(a)):
 for v,ci in ridge_intervals(a[:i],len(a)-i).items():
  for j,(lo,hi) in enumerate(ci): rows.append([i,j+1,v,a[i+j]*1e6,lo*1e6,hi*1e6])
b=pd.DataFrame(rows,columns=['origin','step','level','actual','lower','upper']); b.to_csv(R/'ridge_intervals.csv',index=False); b['covered']=(b.actual>=b.lower)&(b.actual<=b.upper); b['width']=b.upper-b.lower; b['winkler']=b.width+2/(1-b.level)*(np.maximum(b.lower-b.actual,0)+np.maximum(b.actual-b.upper,0)); b.groupby('level')[['covered','width','winkler']].mean().to_csv(R/'ridge_coverage.csv'); print(b.groupby('level')[['covered','width','winkler']].mean())
