import numpy as np
from scipy.stats import t
from sklearn.linear_model import Ridge

def ridge_intervals(h,k):
    # Gaussian log-scale ridge predictive approximation; residual variance with effective df.
    def X(t): return np.column_stack([np.ones(len(t)),t/12,*[f(2*np.pi*j*t/12) for j in [1,2,3] for f in [np.sin,np.cos]]])
    x=X(np.arange(len(h))); future=X(np.arange(len(h),len(h)+k)); z=np.log1p(h)
    penalty=np.diag([0]+[.1]*(x.shape[1]-1)); inv=np.linalg.inv(x.T@x+penalty); beta=inv@x.T@z
    df=len(h)-np.trace(x@inv@x.T); sigma=np.sqrt(np.sum((z-x@beta)**2)/df); se=sigma*np.sqrt(1+np.sum((future@inv@x.T)**2,axis=1)); mu=future@beta
    return {v:np.maximum(0,np.expm1(np.column_stack([mu-t.ppf((1+v)/2,df)*se,mu+t.ppf((1+v)/2,df)*se]))) for v in [.8,.95]}
