"""100-second inverse source comparison, revised sources A/B/C, five noisy seeds.

Fitting uses observations only. Truth, withheld values and coefficient errors are
computed after each fitting clock has stopped. Core solver routines are shared
with the previous fixed-budget experiment; no new optimization method is added.
"""
from pathlib import Path
import argparse,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import lens,numpy as np
from lens import env
from numpy.polynomial import chebyshev as C
from exp.Section5_Inverse.run_budget import run_lens,run_fdm,dump,power_state
from exp.Section5_Inverse.source_cases import SOURCES,FORMULAS,scorer,true_coefficients

def main():
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('--out',type=Path,required=True);ap.add_argument('--reference',type=Path,default=Path(__file__).parent/'out/reference_ABC_expC_2026-12-03')
 ap.add_argument('--seconds',type=float,default=100.);ap.add_argument('--interval',type=float,default=5.)
 ap.add_argument('--n',type=int,default=160);ap.add_argument('--sources',default='A,B,C');ap.add_argument('--methods',default='LENS,FDM')
 ap.add_argument('--noises',default='0,0.01');ap.add_argument('--seeds',default='0,1,2,3,4')
 ap.add_argument('--allow-battery',action='store_true',help='Explicitly permit fixed-time runs on battery and record power status.')
 args=ap.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True);ref=args.reference.resolve()
 if args.seconds<=0 or args.interval<=0:ap.error('Positive budget and record interval required')
 files=[Path(__file__),Path(__file__).with_name('source_cases.py'),Path(__file__).with_name('run_budget.py'),*list((ROOT/'lens').glob('inverse_*.py')),ROOT/'refs/fdm_inverse.py',ROOT/'refs/fdm.py',ROOT/'lens/constrained_lm.py',ROOT/'lens/env.py',ROOT/'lens/__init__.py',ROOT/'exp/Section4.4_Transport/work_profile.py']
 sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
 hashes={p.relative_to(ROOT).as_posix():sha(p) for p in files}
 references={f'{s}_g{ell}_n640.npz':sha(ref/f'{s}_g{ell}_n640.npz') for s in SOURCES for ell in range(3)}
 protocol=dict(version=2,date='2026-12-03',seconds=args.seconds,interval=args.interval,FDM_n=args.n,
  sources=list(SOURCES),source_formulas=FORMULAS,source_degree=16,LENS_K=24,noise_seeds=[0,1,2,3,4],
  noise_rho={'0':0.,'0.01':1e-9},rho_rule='zero without noise, fixed 1e-9 at 1% noise',
  source_initial='1',source_bounds=[.1,3.],normal_sensors=64,dirichlet_points=192,validation_points=257,loads=3,
  lens_warmup_stages=[[0,4],[4,8],[8,12],[16,24]],warmup_steps=80,warmup_stage_max_seconds=min(20.,args.seconds/10),
  temporary_field_mu=1e-8,final_mu=0.,final_ftol=None,final_selection='last completed feasible iterate at or before budget',
  coefficient_error='absolute sum_j=0^16 |eta_j - true continuous Chebyshev series coefficient_j|; full constant coefficient',
  timing='construction and fitting; exclude imports, shared reference IO and post-fit evaluation',
  deadline='current atomic operation may finish after budget; no iterate first completed after deadline is selected',
  early_stop='retain final numerically stationary/stalled state for remaining budget',
  allow_battery=args.allow_battery,power_policy='Explicit user authorization: battery operation in performance mode permitted for this run; record actual telemetry.',
  hashes=hashes,references=references,environment=env.env_info(lens.THREADS))
 meta=out/'protocol.json'
 if meta.exists():
  saved=json.loads(meta.read_text());assert {k:v for k,v in saved.items() if k!='environment'}=={k:v for k,v in protocol.items() if k!='environment'},'Use a new directory for a changed protocol'
 else:dump(meta,protocol)
 for source in args.sources.split(','):
  if source not in SOURCES:raise ValueError(source)
  clean=np.array([np.load(ref/f'{source}_g{ell}_n640.npz')['q'][:64] for ell in range(3)])
  for noise in map(float,args.noises.split(',')):
   for seed in ([0] if noise==0 else map(int,args.seeds.split(','))):
    observed=clean+noise*np.sqrt(np.mean(clean**2,axis=1))[:,None]*np.random.default_rng(seed).standard_normal(clean.shape)
    for method in args.methods.split(','):
     rid=f'{method}_{source}_e{noise:g}_s{seed}';path=out/(rid+'.json')
     if path.exists():print('SKIP',rid,flush=True);continue
     power=power_state()
     if power.get('ac_line_status')==0 and not args.allow_battery:raise RuntimeError('Battery detected: connect power or explicitly pass --allow-battery')
     def progress(rec):
      dump(out/'progress.json',dict(case=rid,**rec));print('PROGRESS',rid,json.dumps(rec),flush=True)
     print('BEGIN',rid,flush=True);rho=0. if noise==0 else 1e-9
     result=(run_lens(observed,args.seconds,rho,args.interval,progress) if method=='LENS' else run_fdm(observed,args.seconds,rho,args.interval,args.n,progress))
     score,x,truth=scorer(source,ref);states=result.pop('snapshots');curve=[]
     arrays=dict(observed=observed,x=x,true_source=truth,true_chebyshev_coefficients=true_coefficients(source))
     for i,state in enumerate(states):
      point={k:v for k,v in state.items() if k not in ('eta','z','tau','fields','q_validation')}
      point.update(score(state['eta'],state['q_validation']));curve.append(point)
      for key in ('eta','z','tau','fields','q_validation'):
       if key in state:arrays[f'{key}_{i:03d}']=np.asarray(state[key])
     eta=np.asarray(result.pop('eta'));np.testing.assert_array_equal(eta,arrays[f'eta_{len(curve)-1:03d}'])
     assert all(v['elapsed']<=args.seconds and v['n_out']==0 for v in curve)
     arrays.update(eta=eta,source=C.chebval(2*x-1,eta))
     result.update(run_id=rid,source=source,formula=FORMULAS[source],method=method,noise=noise,seed=seed,rho=rho,
      budget_seconds=args.seconds,FDM_n=args.n if method=='FDM' else None,eta=eta.tolist(),power_before=power,power_after=power_state(),curve=curve,
      metrics={k:curve[-1][k] for k in ('source_E2','source_Einf','E_q_val','coefficient_L1')})
     np.savez_compressed(path.with_suffix('.npz'),**arrays);dump(path,result)
     print('RESULT',rid,json.dumps(result['metrics']),result['status'],flush=True)
 assert all(sha(ROOT/k)==v for k,v in hashes.items()),'Numerical code changed during experiment'
 assert all(sha(ref/k)==v for k,v in references.items()),'Reference changed during experiment'
 dump(out/'progress.json',dict(status='completed'));print('DONE',flush=True)

if __name__=='__main__':main()
