"""Shared fixed-budget fitting kernels imported by run_three_sources.py.

Reference fields and withheld responses are read only by post-fit scoring.
Accepted iterates are retained without selecting by their true errors.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('LENS_THREADS', '4')
import lens
import numpy as np
import torch
from numpy.polynomial import chebyshev as cheb
from lens import env
from lens.inverse_fit import InverseProblem, solve_joint, prolong
from lens.inverse_data import InverseSource, observation_angles
from refs.fdm_inverse import FDMSourceInverse

_spec = importlib.util.spec_from_file_location('work_profile', ROOT/'exp/Section4.4_Transport/work_profile.py')
_profile = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_profile)
power_state = _profile.power_state



def dump(path, value):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    temporary.replace(path)


def run_lens(observed, budget, rho, interval, progress):
    start = time.perf_counter()
    deadline = start+budget
    snapshots, history, problems = [], [], {}
    previous = state = limits = None
    latest = None
    total_iterations = 0

    def capture(p, z, tau, rec, force=False):
        nonlocal latest
        elapsed = time.perf_counter()-start
        if elapsed <= budget and (rec['iteration']==0 or rec.get('accepted')):
            latest = dict(elapsed=elapsed, M=p.M, K=p.K, z=z.numpy().copy(),
                          tau=tau.numpy().copy(), eta=p.unpack(z)[0].numpy().copy(),
                          loss=rec['loss'], iteration=total_iterations+rec['iteration'])
        if latest is not None and (force or not snapshots or latest['elapsed']-snapshots[-1]['elapsed']>=interval):
            if not snapshots or latest['elapsed']>snapshots[-1]['elapsed']:
                snapshots.append(latest)
                progress({key:latest[key] for key in ('elapsed','M','K','loss','iteration')})

    for stage, (M, K) in enumerate(((0, 4), (4, 8), (8, 12), (16, 24))):
        stage_start = time.perf_counter()
        p = InverseProblem(observed, (0, 1, 2), M, K, lam=.4, rho=rho,
                           mu=1e-8, tmax=limits, exact_weight=10., grid=129)
        problems[M, K] = p
        if state is None:
            z, tau = p.initial()
            limits = p.tlimits
        else:
            z, tau = prolong(previous, p, *state)
        stage_deadline = min(deadline, stage_start+min(20., budget/10))
        z, tau, rows = solve_joint(p, z, tau, rounds=80, deadline=stage_deadline,
                                  state_callback=capture)
        history.extend([dict(stage=stage, M=M, K=K, **row) for row in rows])
        total_iterations += len(rows)
        state, previous = (z, tau), p
        capture(p, z, tau, dict(iteration=0, loss=p.evaluate(z, tau, False)['loss']), True)
        progress(dict(stage=stage, M=M, K=K, iterations=total_iterations,
                      elapsed=time.perf_counter()-start))
    p.mu = 0.
    z, tau, rows = solve_joint(p, z, tau, rounds=100000, deadline=deadline,
                              ftol=None, state_callback=capture)
    history.extend([dict(stage=4, M=p.M, K=p.K, **row) for row in rows])
    total_iterations += len(rows)
    capture(p, z, tau, dict(iteration=-1), True)
    fit_seconds = time.perf_counter()-start
    # If the last completed state fell between observer intervals, retain it.
    eta = p.unpack(z)[0].numpy().copy()
    if not snapshots or not np.array_equal(snapshots[-1]['z'], z.numpy()):
        assert latest is not None and np.array_equal(latest['z'], z.numpy())
        snapshots.append(latest)
    status = 'time_limit' if fit_seconds >= budget else 'numerical_stop'
    # No training data or objective is evaluated below this point.
    _, _, angles = observation_angles()
    for snapshot in snapshots:
        model = problems[snapshot['M'], snapshot['K']]
        metrics = model.field_metrics(torch.tensor(snapshot['z']), angles)
        snapshot['q_validation'] = np.array([m['q'] for m in metrics])
        snapshot['n_out'] = sum(m['n_out'] for m in metrics)
    return dict(status=status, fit_seconds=fit_seconds, history=history, snapshots=snapshots,
                iterations=total_iterations, eta=eta, tlimits=limits,
                source_min=float((p.unpack(z)[0] @ p.Tsource).min()),
                source_max=float((p.unpack(z)[0] @ p.Tsource).max()))


def run_fdm(observed, budget, rho, interval, n, progress):
    start = time.perf_counter()
    problem = FDMSourceInverse(observed, n=n, degree=16, rho=rho, forward_tol=2e-10)
    problem.started = start
    snapshots, latest = [], None

    def capture(current, rec):
        nonlocal latest
        if rec['elapsed']<=budget and (rec['iteration']==0 or rec.get('accepted')):
            latest = dict(elapsed=rec['elapsed'], eta=current['eta'].copy(),
                          fields=np.array(current['fields']), loss=current['loss'],
                          iteration=rec['iteration'])
            if not snapshots or latest['elapsed']-snapshots[-1]['elapsed']>=interval:
                snapshots.append(latest)

    result = problem.solve(max_steps=100000, seconds=budget, state_callback=capture,
                           callback=lambda r: progress({k:v for k,v in r.items() if k!='eta'}))
    fit_seconds = time.perf_counter()-start
    if latest is None:
        raise RuntimeError('Initial feasible state not ready within the budget')
    if not snapshots or snapshots[-1]['iteration']!=latest['iteration']:
        snapshots.append(latest)
    for snapshot in snapshots:
        snapshot['q_validation'] = problem.validation_responses(snapshot)
        snapshot['n_out'] = 0
    values = problem.source_check @ result['eta']
    return dict(status=result['status'], fit_seconds=fit_seconds, history=result['history'],
                snapshots=snapshots, iterations=len(result['history'])-1, eta=result['eta'],
                source_min=float(values.min()), source_max=float(values.max()),
                forward=result['forward'], build_seconds=problem.build_seconds)
