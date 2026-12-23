"""Non-negative ridge ODME using each split's released counts and prior."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize


def solve_ridge(operator, counts, prior, regularization=0.05):
    operator = sparse.csr_matrix(operator)
    counts, prior = np.asarray(counts, float), np.asarray(prior, float)
    if regularization <= 0 or operator.shape != (len(counts), len(prior)):
        raise ValueError('Invalid dimensions or regularization')
    if not all(np.isfinite(x).all() for x in (operator.data, counts, prior)) or (prior < 0).any():
        raise ValueError('Invalid input values')

    # The dual has one variable per measured link, not per path (often 50x fewer).
    # Recover f=max(0, b-A.T@y/lambda); its optimum satisfies y=A@f-c.
    def flows(dual):
        return np.maximum(0, prior - operator.T @ dual / regularization)

    def objective(dual):
        flow = flows(dual)
        value = 0.5 * (dual @ dual) + counts @ dual + 0.5 * regularization * (flow @ flow)
        return value, dual + counts - operator @ flow

    def hessian(dual):
        active = operator[:, flows(dual) > 0]
        return np.eye(len(counts)) + (active @ active.T).toarray() / regularization

    result = minimize(objective, np.zeros(len(counts)), jac=True, hess=hessian,
                      method='trust-exact', options={'gtol': 1e-7, 'maxiter': 1000})
    flow = flows(result.x)
    residual, deviation = operator @ flow - counts, flow - prior
    gradient = operator.T @ residual + regularization * deviation
    projected = np.where((flow <= 1e-8) & (gradient > 0), 0, gradient)
    scale = max(1.0, float(np.max(np.abs(operator.T @ counts))))
    kkt_relative = float(np.max(np.abs(projected)) / scale)
    # An iteration limit can precede SciPy's strict stopping rule; certify the
    # convex solution using its projected gradient and record solver status.
    if not np.isfinite(flow).all() or kkt_relative > 1e-7:
        raise RuntimeError(f'Solver failed: {result.message}; relative KKT={kkt_relative}')
    return flow, {'iterations': int(result.nit),
                      'objective': float(0.5 * (residual @ residual + regularization * (deviation @ deviation))),
                      'relative_kkt': kkt_relative, 'solver_status': str(result.message)}


def build_panel(release, panel, split):
    folder = release / 'task4' / panel / split
    template = pd.read_csv(folder / 'sample_submission_path_flow.csv', dtype={'path_id': str})
    prior = pd.read_csv(folder / 'synthetic_weak_prior.csv', dtype={'path_id': str}).set_index('path_id')
    counts = pd.read_csv(folder / 'synthetic_link_counts.csv', dtype={'link_id': str}).set_index('link_id')
    if template.path_id.duplicated().any() or prior.index.has_duplicates or counts.index.has_duplicates:
        raise ValueError('Duplicate task4 keys')
    if set(template.path_id) != set(prior.index):
        raise ValueError('Prior coverage mismatch')
    incidence = pd.read_csv(release / 'corridors' / panel / 'network/path_link_incidence.csv',
                            usecols=['link_id', 'path_id'], dtype=str).drop_duplicates()
    if not set(counts.index) <= set(incidence.link_id):
        raise ValueError('Measured link missing from operator')
    incidence = incidence[incidence.link_id.isin(counts.index)]
    li = {key: i for i, key in enumerate(counts.index)}
    pi = {key: i for i, key in enumerate(template.path_id)}
    rr, cc = incidence.link_id.map(li), incidence.path_id.map(pi)
    if cc.isna().any():
        raise ValueError('Unknown path in operator')
    operator = sparse.csr_matrix((np.ones(len(rr)), (rr.to_numpy(int), cc.to_numpy(int))),
                                  shape=(len(counts), len(template)))
    count = counts['count'].to_numpy(float)
    base = prior.reindex(template.path_id).path_flow.to_numpy(float)
    flow, diagnostics = solve_ridge(operator, count, base)
    template['path_flow'] = flow
    diagnostics.update(panel=panel, split=split,
        link_relative_l1=float(np.abs(operator @ flow - count).sum() / max(np.abs(count).sum(), 1e-12)),
        prior_relative_l1=float(np.abs(flow-base).sum() / max(np.abs(base).sum(), 1e-12)))
    return template, diagnostics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--release-root', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    diagnostics, pieces = [], []
    for panel_dir in sorted((args.release_root / 'task4').iterdir()):
        if not panel_dir.is_dir():
            continue
        for split in ('validation', 'private'):
            frame, detail = build_panel(args.release_root, panel_dir.name, split)
            pieces.append(frame)
            diagnostics.append(detail)
            print(json.dumps(detail), flush=True)
    pd.concat(pieces, ignore_index=True).to_csv(args.output, index=False)
    args.output.with_suffix('.diagnostics.json').write_text(json.dumps(diagnostics, indent=2))


if __name__ == '__main__':
    main()
