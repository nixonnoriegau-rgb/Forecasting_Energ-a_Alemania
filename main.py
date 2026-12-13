import os
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from src.data import load
from src.models import forecast_hgb,forecast_seasonal_naive
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.graphics.gofplots import qqplot
from sklearn.linear_model import Ridge
import warnings,sys,json
warnings.filterwarnings('ignore')
R=Path(__file__).parent/'results'; R.mkdir(exist_ok=True)
y,monthly=load(sys.argv[1] if len(sys.argv)>1 else 'data/germany_energy.csv'); a=y.to_numpy()/1e6; n=len(a)-12
monthly.to_csv(R/'monthly.csv')
configs=[((p,d,q),(P,D,Q,12),log) for p,d,q,P,D,Q in [(0,0,0,0,1,0),(1,0,0,0,1,0),(2,0,0,0,1,0),(0,0,1,0,1,0),(1,0,1,0,1,0),(1,0,0,1,1,0),(0,0,1,0,1,1),(1,1,0,1,0,0),(2,1,0,1,0,0),(3,1,0,1,1,0),(1,1,1,0,1,0)] for log in [False,True]]
def sar(h,k,c):
 o,s,l=c; z=np.log1p(h) if l else h; f=SARIMAX(z,order=o,seasonal_order=s,enforce_stationarity=True,enforce_invertibility=True).fit(disp=False,maxiter=150)
 if not f.mle_retvals['converged']: raise ValueError('no convergence')
 g=f.get_forecast(k); inv=lambda x: np.maximum(0,np.expm1(x) if l else x); return inv(np.asarray(g.predicted_mean)),f,{v:inv(np.asarray(g.conf_int(alpha=1-v))) for v in [.8,.95]}
def ridge(h,k):
 def X(t): return np.column_stack([t/12,*[f(2*np.pi*j*t/12) for j in [1,2,3] for f in [np.sin,np.cos]]])
 t=np.arange(len(h)); return np.maximum(0,np.expm1(Ridge(alpha=.1).fit(X(t),np.log1p(h)).predict(X(np.arange(len(h),len(h)+k)))))
def score(x,p): return 100*np.abs(x-p).sum()/np.abs(x).sum()
rows=[]
for c in configs:
 try:
  scores=[score(a[i:i+6],sar(a[:i],6,c)[0]) for i in range(36,n-5,3)]
  rows.append((np.mean(scores),c))
 except Exception: pass
rows.sort(); best=rows[0][1]; pd.DataFrame([(str(c),v) for v,c in rows],columns=['config','validation_WAPE']).to_csv(R/'selection.csv',index=False); print("Configuración SARIMA seleccionada:", best, flush=True)
models={'Seasonal Naive':lambda h,k:forecast_seasonal_naive(h,k),'SARIMA':lambda h,k:sar(h,k,best)[0],'HistGradientBoosting':lambda h,k:forecast_hgb(h,k,y.index[0]),'Ridge Fourier':ridge,'ETS':lambda h,k:np.maximum(0,ExponentialSmoothing(h,trend='add',damped_trend=True,seasonal='mul',seasonal_periods=12).fit().forecast(k))}
records=[]; intervals=[]
for i in range(n,len(a)):
 k=len(a)-i
 for name,fn in models.items():
  try: p=fn(a[:i],k)
  except Exception as e: print(name,i,e); continue
  for j,v in enumerate(p): records.append([name,i,j+1,a[i+j]*1e6,v*1e6])
 try:
  p,f,b=sar(a[:i],k,best)
  for v,ci in b.items():
   for j,(lo,hi) in enumerate(ci): intervals.append([i,j+1,v,a[i+j]*1e6,lo*1e6,hi*1e6])
 except Exception as e: print(e)
d=pd.DataFrame(records,columns=['model','origin','step','actual','prediction']); d.to_csv(R/'predictions.csv',index=False)
def metrics(g):
 e=g.prediction-g.actual; return dict(MAE=np.abs(e).mean(),RMSE=np.sqrt((e**2).mean()),WAPE=score(g.actual,g.prediction),bias=e.mean())
out=[]
for mode in ['holdout','walk_forward']:
 for h in [1,3,6,12]:
  for name,g in d.groupby('model'):
   g=g[(g.step<=h)&(g.origin<=len(a)-h)]; g=g[g.origin==n] if mode=='holdout' else g
   if len(g): out.append(dict(mode=mode,horizon=h,model=name,origins=g.origin.nunique(),**metrics(g),WAPE_sd=g.assign(abs_error=(g.prediction-g.actual).abs(), abs_actual=g.actual.abs()).groupby('origin')[['abs_error','abs_actual']].sum().pipe(lambda x: (100*x.abs_error/x.abs_actual).std())))
m=pd.DataFrame(out); m.to_csv(R/'metrics.csv',index=False); print(m.to_string(index=False),flush=True)
b=pd.DataFrame(intervals,columns=['origin','step','level','actual','lower','upper']); b.to_csv(R/'intervals.csv',index=False); b['covered']=(b.actual>=b.lower)&(b.actual<=b.upper); b['width']=b.upper-b.lower; b['winkler']=b.width+2/(1-b.level)*(np.maximum(b.lower-b.actual,0)+np.maximum(b.actual-b.upper,0)); b.groupby('level')[['covered','width','winkler']].mean().to_csv(R/'coverage.csv')
p,f,ci=sar(a[:n],12,best); burn=max(f.loglikelihood_burn,f.nobs_diffuse); r=f.filter_results.standardized_forecasts_error[0,burn:]; r=r[np.isfinite(r)]; df=sum(best[0][::2])+sum(best[1][:3:2]); acorr_ljungbox(r,lags=[6,12],model_df=df,return_df=True).to_csv(R/'ljung_box.csv'); fig,ax=plt.subplots(2,2,figsize=(10,7)); ax[0,0].plot(r); ax[0,1].hist(r); qqplot(r,line='s',ax=ax[1,0]); plot_acf(r,lags=min(20,len(r)-1),ax=ax[1,1]); fig.tight_layout(); fig.savefig(R/'residuals.png'); plt.close(fig)
fig,ax=plt.subplots(figsize=(10,5)); ax.plot(y.index[-36:],y.iloc[-36:],label='Real'); ax.plot(y.index[-12:],p*1e6,label='SARIMA');
for v in [.95,.8]: ax.fill_between(y.index[-12:],ci[v][:,0]*1e6,ci[v][:,1]*1e6,alpha=.2,label=str(v));
ax.legend(); fig.tight_layout(); fig.savefig(R/'intervals.png'); print('DONE',flush=True)
