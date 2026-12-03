"""Independent n640 labels for the revised A/B/C sources; no inverse fitting."""
from pathlib import Path
import argparse,gc,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import lens,numpy as np
from lens.inverse_data import Control,observation_angles,reference_record
from exp.Section5_Inverse.source_cases import PaperSource,FORMULAS

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--sources',default='A,B,C');ap.add_argument('--refinement',action='store_true');args=ap.parse_args()
 out=args.out;out.mkdir(parents=True,exist_ok=True)
 _,s,v=observation_angles();angles=np.r_[s,v]
 for name in args.sources.split(','):
  for ell in range(3):
   for n in ((640,320) if args.refinement and ell==0 else (640,)):
    path=out/f'{name}_g{ell}_n{n}.npz'
    if path.exists():print('SKIP',path.name,flush=True);continue
    print('BEGIN',name,ell,n,flush=True)
    p,q,r=reference_record(PaperSource(name),Control(ell),n,angles)
    assert r['status']=='converged' and r['minimum_discrete_eigenvalue']>0 and r['residual']<2.1e-8,r
    np.savez_compressed(path,x=p.xs,y=p.ys,u=p.U,inside=p.ins,unknown=p.intm,q=q,angles=angles,sensor_angles=s,validation_angles=v)
    r['formula']=FORMULAS[name];path.with_suffix('.json').write_text(json.dumps(r,indent=2)+'\n',encoding='utf-8')
    print('RESULT',name,ell,n,json.dumps(r),flush=True);del p;gc.collect()
 print('DONE',flush=True)
