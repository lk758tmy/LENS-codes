"""Paper Section 5 sources A/B/C (2026-12 revision); legacy names stay separate."""
import math
from functools import lru_cache
import numpy as np
from numpy.polynomial import chebyshev as C
from scipy.fft import dct
from scipy.special import iv,jv

SOURCES=('A','B','C')
FORMULAS={
 'A':'1+0.3*sin(2*pi*x)+0.15*cos(6*pi*x)',
 'B':'0.7+0.6*exp(-0.5*((x-0.5)/0.12)^2)',
 'C':'exp(x-0.5)'}
DESCRIPTION={'A':'oscillatory','B':'Gaussian peak','C':'exponential'}
class PaperSource:
 def __init__(self,name):
  if name not in SOURCES:raise ValueError(name)
  self.name=name
 def __call__(self,x):
  x=np.asarray(x,float)
  if self.name=='A':return 1+.3*np.sin(2*np.pi*x)+.15*np.cos(6*np.pi*x)
  if self.name=='B':return .7+.6*np.exp(-.5*((x-.5)/.12)**2)
  return np.exp(x-.5)

@lru_cache(None)
def true_coefficients(name,degree=16):
 """Continuous Chebyshev series, truncated after degree; full constant term."""
 j=np.arange(degree+1);c=np.zeros(degree+1)
 if name=='A':
  c[0]=1-.15*jv(0,3*np.pi)
  odd=j%2==1;even=(j%2==0)&(j>0)
  c[odd]=-.6*(-1.)**((j[odd]-1)//2)*jv(j[odd],np.pi)
  c[even]=-.3*(-1.)**(j[even]//2)*jv(j[even],3*np.pi)
 elif name=='B':
  a=1/(16*.12**2);even=j%2==0
  c[even]=1.2*np.exp(-a)*(-1.)**(j[even]//2)*iv(j[even]//2,a)
  c[0]=.7+.6*np.exp(-a)*iv(0,a)
 else:
  c=np.where(j==0,1.,2.)*iv(j,.5)
 n=8192;nodes=np.cos(np.pi*(np.arange(n)+.5)/n)
 check=(dct(PaperSource(name)((nodes+1)/2),type=2)/n)[:degree+1];check[0]/=2
 np.testing.assert_allclose(c,check,atol=2e-15,rtol=0)
 c.setflags(write=False)
 return c

def scorer(label,reference):
 from pathlib import Path
 validation=np.array([np.load(Path(reference)/f'{label}_g{ell}_n640.npz')['q'][64:] for ell in range(3)])
 nodes,weight=np.polynomial.legendre.leggauss(256);truth=PaperSource(label)((nodes+1)/2)
 x=np.linspace(0,1,1001);true_grid=PaperSource(label)(x);coeff=true_coefficients(label)
 def score(eta,response):
  q_each=np.linalg.norm(response-validation,axis=1)/np.linalg.norm(validation,axis=1)
  return dict(source_E2=float(np.sqrt(weight@((C.chebval(nodes,eta)-truth)**2)/(weight@(truth**2)))),
   source_Einf=float(max(abs(C.chebval(2*x-1,eta)-true_grid))/max(abs(true_grid))),
   E_q_val=float(np.sqrt(np.mean(q_each**2))),coefficient_L1=float(abs(np.pad(eta,(0,len(coeff)-len(eta)))-coeff).sum()))
 return score,x,true_grid
