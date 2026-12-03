"""Export revised Section 5: three sources, 100 s, five seeds; no fitting."""
from pathlib import Path
import argparse,json,re,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import lens,numpy as np
from numpy.polynomial import chebyshev as C
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from exp.Section5_Inverse.source_cases import SOURCES,PaperSource,FORMULAS,true_coefficients

def main():
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('--data-root',type=Path,default=Path(__file__).parent/'out/budget100_ABC_expC_2026-12-03')
 ap.add_argument('--out',type=Path,default=Path(__file__).parent/'generated_ABC_expC_100s')
 ap.add_argument('--no-paper-check',action='store_true');args=ap.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
 protocol=json.loads((args.data_root/'protocol.json').read_text());budget=protocol['seconds'];assert budget==100
 rows=[json.loads(p.read_text()) for p in args.data_root.glob('*_s*.json')]
 expected={(m,s,e,k) for m in ('LENS','FDM') for s in SOURCES for e in (0.,.01) for k in ([0] if e==0 else range(5))}
 actual={(r['method'],r['source'],r['noise'],r['seed']) for r in rows}
 assert actual==expected and len(rows)==36,(len(rows),expected-actual)
 for r in rows:
  assert r['budget_seconds']==budget and all(v['elapsed']<=budget and v['n_out']==0 for v in r['curve']),r['run_id']
  with np.load(args.data_root/(r['run_id']+'.npz')) as d:
   np.testing.assert_array_equal(d['eta'],d[f'eta_{len(r["curve"])-1:03d}'])
   np.testing.assert_allclose(r['metrics']['coefficient_L1'],abs(d['eta']-true_coefficients(r['source'])).sum(),atol=1e-15,rtol=1e-12)
   np.testing.assert_array_equal(d['true_source'],PaperSource(r['source'])(d['x']))
 def group(method,source,noise):return sorted([r for r in rows if (r['method'],r['source'],r['noise'])==(method,source,noise)],key=lambda r:r['seed'])
 keys=('source_E2','source_Einf','E_q_val','coefficient_L1')
 def fmt(values,key):
  a=np.asarray(values)*(1 if key=='coefficient_L1' else 100)
  def number(value,precision):
   mantissa,mark,exponent=f'{value:.{precision}g}'.partition('e')
   return mantissa+(r'\times10^{'+str(int(exponent))+'}' if mark else '')
  return number(a[0],3) if len(a)==1 else number(a.mean(),3)+r' \pm '+number(a.std(ddof=1),2)
 table=[];groups=[]
 for s in SOURCES:
  for noise in (0.,.01):
   for method in ('LENS','FDM'):
    g=group(method,s,noise);values={k:[r['metrics'][k] for r in g] for k in keys}
    table.append(f'{s} & '+('0' if noise==0 else r'1\%')+f' & {method} & '+' & '.join('$'+fmt(values[k],k)+'$' for k in keys)+r' \\')
    groups.append(dict(source=s,noise=noise,method=method,count=len(g),
      **{k:dict(mean=float(np.mean(v)),std=float(np.std(v,ddof=1)) if len(v)>1 else 0.) for k,v in values.items()},
      active_seconds=[r['fit_seconds'] for r in g],iterations=[r['iterations'] for r in g],statuses=[r['status'] for r in g],
      final_checkpoint_seconds=[r['curve'][-1]['elapsed'] for r in g]))
 body='\n'.join(table)+'\n';(out/'table_inverse_body.tex').write_text(body,encoding='utf-8')
 compact=lambda s:re.sub(r'\s+','',s)
 if not args.no_paper_check:assert compact(body) in compact((ROOT/'report/main25.tex').read_text(encoding='utf-8')),'Table differs from paper copy'
 dense_path=args.data_root/'fdm_iteration_curves.json';dense=json.loads(dense_path.read_text())['curves'] if dense_path.exists() else {}
 grid=np.unique(np.r_[0.,budget,*[p['elapsed'] for r in rows for p in r['curve']],*[p['elapsed'] for curve in dense.values() for p in curve]])
 grid=grid[(grid>=0)&(grid<=budget)]
 def curve(record,key):
  points=dense.get(record['run_id'],record['curve'])
  if record['method']=='FDM' and key=='source_E2' and record['run_id'] not in dense:
   nodes,w=np.polynomial.legendre.leggauss(256);truth=PaperSource(record['source'])((nodes+1)/2)
   points=[dict(elapsed=h['elapsed'],source_E2=float(np.sqrt(w@((C.chebval(nodes,h['eta'])-truth)**2)/(w@(truth**2))))) for h in record['history'] if h['elapsed']<=budget and (h['iteration']==0 or h.get('accepted'))]
  t=np.array([p['elapsed'] for p in points]);v=np.array([p[key] for p in points]);idx=np.maximum(np.searchsorted(t,grid,side='right')-1,0)
  return 100*v[idx]
 plt.rcParams.update({'font.family':'serif','font.size':10,'mathtext.fontset':'dejavuserif'})
 colors={'LENS':'#2166ac','FDM':'#c45d17'}
 fig,axes=plt.subplots(1,3,figsize=(7.6,2.65))
 for ax,s in zip(axes,SOURCES):
  d=np.load(args.data_root/(group('LENS',s,0)[0]['run_id']+'.npz'));x=d['x']
  ax.plot(x,d['true_source'],color='black',lw=1.5,label='True source',zorder=2)
  for noise in (0.,.01):
   values=np.array([np.load(args.data_root/(r['run_id']+'.npz'))['source'] for r in group('LENS',s,noise)])
   ax.plot(x,values.mean(0),color=colors['LENS'],ls='-' if noise==0 else '--',lw=.65,
     label='LENS, '+('no noise' if noise==0 else '1% noise'))
   if len(values)>1:ax.fill_between(x,values.min(0),values.max(0),color=colors['LENS'],alpha=.13,lw=0)
  ax.set(xlabel='$x$',title=f'Source {s}',xlim=(0,1));ax.grid(alpha=.2)
 axes[0].set_ylabel('$f(x)$')
 handles,labels=axes[0].get_legend_handles_labels()
 fig.subplots_adjust(left=.07,right=.965,bottom=.29,top=.88,wspace=.3)
 fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.52,.005),ncol=3,frameon=False,fontsize=10,columnspacing=1.6,handlelength=2.4)
 for ext in ('pdf','png'):fig.savefig(out/f'inverse_sources.{ext}',**({'metadata':{'CreationDate':None,'ModDate':None}} if ext=='pdf' else {'dpi':220}))
 plt.close(fig)
 fig,axes=plt.subplots(2,3,figsize=(7.6,4.55),sharex=True)
 handles=[];labels=[]
 for col,s in enumerate(SOURCES):
  axes[0,col].set_title(f'Source {s}')
  for row,key in enumerate(('source_E2','E_q_val')):
   ax=axes[row,col]
   for method in ('LENS','FDM'):
    for noise in (0.,.01):
     v=np.array([curve(r,key) for r in group(method,s,noise)])
     line,=ax.step(grid,v.mean(0),where='post',color=colors[method],ls='-' if noise==0 else '--',lw=.8,
       label=method+', '+('no noise' if noise==0 else '1% noise'))
     if len(v)>1:ax.fill_between(grid,v.min(0),v.max(0),step='post',color=colors[method],alpha=.13,lw=0)
     if row==col==0:handles.append(line);labels.append(line.get_label())
   ax.set_yscale('log');ax.set_xlim(0,budget);ax.grid(alpha=.22)
   if col==0:ax.set_ylabel(r'$E_2^f$ (%)' if row==0 else r'$E_q^{\mathrm{val}}$ (%)')
   if row==1:ax.set_xlabel('Elapsed time (s)')
 fig.subplots_adjust(left=.09,right=.965,bottom=.17,top=.94,wspace=.35,hspace=.17)
 fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.52,.005),ncol=4,frameon=False,fontsize=10,columnspacing=1.,handlelength=2.4)
 for ext in ('pdf','png'):fig.savefig(out/f'inverse_error_time.{ext}',**({'metadata':{'CreationDate':None,'ModDate':None}} if ext=='pdf' else {'dpi':220}))
 plt.close(fig)
 summary=dict(version=2,budget_seconds=budget,cases=len(rows),source_labels=list(SOURCES),source_formulas=FORMULAS,
  source_degree=16,field_order=24,FDM_n=protocol['FDM_n'],noise_seeds=protocol['noise_seeds'],groups=groups,
  coefficient_L1_definition='sum j=0..16 abs(recovered coefficient - continuous true Chebyshev series coefficient); absolute, not percent',
  figures=dict(inverse_sources='1x3; LENS only, true source thick; noisy mean and range over five seeds',inverse_error_time='2x3; columns A/B/C; rows source_E2/E_q_val; four method/noise curves'))
 (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
 lines=['# Section 5: three sources, 100 seconds, five noisy seeds','',
  'A = previous oscillatory source B; B = Gaussian with simple offset 0.82; C = smooth layer.',
  'Noiseless: one run per method/source. 1% noise: all five seeds 0--4, without selection. 36 runs total.',
  'Metrics other than coefficient L1 are percentages; the coefficient L1 is absolute. Noise rows are mean plus/minus sample standard deviation.',
  'Budget includes construction and initialization; excludes imports, shared label IO, saving and post-fit evaluation. Final feasible iterate at/before 100 seconds is used; numerically stopped values are retained.',
  '', '|Source|Noise|Method|E2f %|Einff %|Eqval %|Coefficient L1|', '|---|---:|---|---:|---:|---:|---:|']
 for g in groups:
  values=[fmt([r['metrics'][k] for r in group(g['method'],g['source'],g['noise'])],k).replace('\\pm','+/-') for k in keys]
  lines.append(f"|{g['source']}|{100*g['noise']:g}%|{g['method']}|"+'|'.join(values)+'|')
 lines+=['','## Actual completion details','', '|Source|Noise|Method|Iterations by seed|Final checkpoint seconds|Status|','|---|---:|---|---|---|---|']
 for g in groups:lines.append(f"|{g['source']}|{100*g['noise']:g}%|{g['method']}|{g['iterations']}|"+', '.join(f'{s:.3f}' for s in g['final_checkpoint_seconds'])+'|'+', '.join(g['statuses'])+'|')
 (out/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
 print(json.dumps(dict(cases=len(rows),groups=groups),indent=2))

if __name__=='__main__':main()
