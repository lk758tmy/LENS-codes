"""Independent post-fit audit of the revised 36 inverse records; no fitting."""
from pathlib import Path
import argparse,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import lens,numpy as np,torch
from lens.inverse_fit import InverseProblem
from lens.inverse_diagnostics import audit,discrepancy
from lens.inverse_data import observation_angles
from refs.fdm_inverse import FDMSourceInverse
from exp.Section5_Inverse.source_cases import SOURCES,scorer,true_coefficients

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--data-root',type=Path,required=True)
 ap.add_argument('--reference',type=Path,default=Path(__file__).parent/'out/reference_ABC_expC_2026-12-03');args=ap.parse_args()
 paths=sorted(args.data_root.glob('*_s*.json'));assert len(paths)==36,len(paths)
 results=[];curves={};hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for path in paths for p in (path,path.with_suffix('.npz'))}
 for path in paths:
  rec=json.loads(path.read_text());score,_,_=scorer(rec['source'],args.reference)
  with np.load(path.with_suffix('.npz')) as data:
   i=len(rec['curve'])-1;eta=data['eta'];saved=data[f'q_validation_{i:03d}']
   np.testing.assert_array_equal(eta,data[f'eta_{i:03d}'])
   np.testing.assert_allclose(abs(eta-true_coefficients(rec['source'])).sum(),rec['metrics']['coefficient_L1'],rtol=1e-12,atol=1e-15)
   for k,v in score(eta,saved).items():np.testing.assert_allclose(v,rec['metrics'][k],rtol=1e-11,atol=1e-14)
   assert all(v['elapsed']<=100 and v['n_out']==0 for v in rec['curve'])
   if rec['method']=='LENS':
    p=InverseProblem(data['observed'],(0,1,2),16,24,tmax=rec['tlimits'],rho=rec['rho'],exact_weight=10.,grid=129)
    z=torch.tensor(data[f'z_{i:03d}']);tau=torch.tensor(data[f'tau_{i:03d}']);feasible=p.feasible(z);assert feasible,path
    evaluated=p.evaluate(z,tau,False);np.testing.assert_allclose(evaluated['loss'],rec['curve'][-1]['loss'],rtol=1e-8,atol=1e-15)
    physical=audit(p,z,args.reference,rec['source']);assert max(f['source_pde_max'] for f in physical)<1e-7,(path,physical)
    assert all(f['n_out']==0 for f in physical)
    validation=p.field_metrics(z,observation_angles()[2]);computed=np.array([v['q'] for v in validation])
    np.testing.assert_allclose(computed,saved,rtol=1e-10,atol=1e-12)
    extra=InverseProblem(data['observed'],(0,1,2),16,24,tmax=rec['tlimits'],rho=rec['rho'],exact_weight=10.,grid=97);extra.curvature_floor=.1
    ee,fields=extra.unpack(z);st=extra.basis.build(ee,False);chart=[]
    for ell,(theta,gamma) in enumerate(zip(fields,extra.gamma)):
     a,_=extra.basis.omega_coefficients(st,theta,gamma,False);chart.append(float(((a@extra.Tgrid).T@extra.Pttgrids[ell]).max()))
    assert all(v<0 for v in chart),(path,chart)
    result=dict(run_id=rec['run_id'],training_129_grid_feasible=feasible,additional_97_grid_floor01=extra.feasible(z),
      chart_max_wtt_97=chart,additional_97_strictly_concave=True,physical_fields=physical,actual_boundary=discrepancy(p,z))
   else:
    assert all(v['min_eigenvalue']>0 and v['residual_inf']<=2e-10 for v in rec['forward']),path
    assert .1-1e-9<=rec['source_min']<=rec['source_max']<=3+1e-9
    p=FDMSourceInverse(data['observed'],n=rec['FDM_n'],degree=16,rho=rec['rho'],forward_tol=2e-10)
    current=None;curve=[]
    for h in rec['history']:
     if h['elapsed']>100 or (h['iteration'] and not h.get('accepted')):continue
     current=p.evaluate(np.array(h['eta']),None if current is None else current['fields'],jacobian=False)
     assert abs(current['loss']-h['loss'])<1e-10,(path,h['iteration'])
     response=p.validation_responses(current);curve.append(dict(elapsed=h['elapsed'],iteration=h['iteration'],**score(current['eta'],response)))
    np.testing.assert_allclose(response,saved,atol=1e-7,rtol=0)
    curves[rec['run_id']]=curve;result=dict(run_id=rec['run_id'],convex_discrete_fields=True,forward=rec['forward'],final_replay_max_q_difference=float(max(abs(response-saved).ravel())))
   peer=path.with_name(path.name.replace(rec['method'],'FDM' if rec['method']=='LENS' else 'LENS',1))
   with np.load(peer.with_suffix('.npz')) as d:np.testing.assert_array_equal(data['observed'],d['observed'])
  results.append(result);print('PASS',rec['run_id'],flush=True)
 expected={(m,s,e,k) for m in ('LENS','FDM') for s in SOURCES for e in (0.,.01) for k in ([0] if e==0 else range(5))}
 actual={tuple(json.loads(p.read_text())[k] for k in ('method','source','noise','seed')) for p in paths};assert expected==actual
 assert all(hashlib.sha256((args.data_root/k).read_bytes()).hexdigest()==v for k,v in hashes.items())
 (args.data_root/'final_audit.json').write_text(json.dumps(results,indent=2)+'\n',encoding='utf-8')
 (args.data_root/'fdm_iteration_curves.json').write_text(json.dumps(dict(provenance='Post-fit forward replay of every accepted source iterate; original elapsed times retained and final responses checked.',curves=curves),indent=2)+'\n',encoding='utf-8')
 (args.data_root/'audit_integrity.json').write_text(json.dumps(dict(runs=36,unchanged_input_sha256=hashes,paired_observations_identical=True,five_noise_seeds=[0,1,2,3,4]),indent=2)+'\n',encoding='utf-8')
 print('PASS all 36 final states and five paired noise seeds for each source.')

if __name__=='__main__':main()
