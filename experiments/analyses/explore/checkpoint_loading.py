"""Torch-side helpers of the landscape analyses: the forecasting evaluator module and checkpoint loading (read only)."""
import importlib

import numpy as np

from experiments.analyses.explore.landscape_inputs import read_json, sha


def evaluator():
    """The forecasting evaluator (predict, load_our_model, selected_checkpoint), the module the fate pipeline's
    evaluator() returns."""
    return importlib.import_module('experiments.forecasting.unified_evaluator')


def load_chreode(round_cfg, device):
    """The model of a run: the selected checkpoint (checkpoint_best_val.pt, sha256 equal to the export summary) rebuilt
    as the forecasting evaluator's load_our_model does, with cfg and tau_init read from the checkpoint's own metadata.
    Returns (model, summary, checkpoint metadata)."""
    import torch
    from cellworldmodel.benchmark.registry import build_model
    summary = read_json(round_cfg['export'] / 'summary.json')
    path = round_cfg['run'] / 'checkpoint_best_val.pt'
    if str(path) != summary['checkpoint']:
        raise SystemExit(f'{path} is not the checkpoint named by the export summary')
    if sha(path) != summary['checkpoint_sha256']:
        raise SystemExit(f'{path} differs from the export record')
    ck = torch.load(path, map_location='cpu', weights_only=False)
    model = build_model(str(ck.get('method', 'm10')), 128, dict(ck['cfg']), tau_init=float(ck['tau_init'])).to(device)
    model.load_state_dict(ck['model_state_dict'], strict=True)
    model.eval()
    meta = {k: ck.get(k) for k in ('method', 'dataset', 'epochs', 'pcs', 'n_params', 'split_seed', 'model_seed',
                                   'tau_init', 'representation_dir')}
    meta['cfg_keys'] = sorted(ck['cfg'])
    meta['dit_size'] = ck['cfg'].get('dit_size')
    meta['wdit_stochastic_landscape'] = ck['cfg'].get('wdit_stochastic_landscape')
    return model, summary, meta


def noise_check(model, summary):
    """alpha(2), alpha(4) and sigma of the loaded model against the export summary's record (the noise parameters the
    self-coupling core records at export)."""
    import torch
    dev = next(model.parameters()).device
    with torch.no_grad():
        alpha = {f'{d:g}': float(model.alpha_gate(torch.tensor([float(d)], device=dev)).item()) for d in (2.0, 4.0)}
        sigma = model.sigma.detach().cpu().numpy().astype(np.float64)
    rec = summary['noise']
    return {'alpha': alpha, 'alpha_max_abs_diff': max(abs(alpha[k] - rec['alpha'][k]) for k in alpha),
            'sigma_max_abs_diff': float(np.abs(sigma - np.asarray(rec['sigma'])).max()),
            'stochastic_landscape': bool(getattr(model, 'stochastic_landscape', False)),
            'curl_update': getattr(model, 'curl_update', None), 'class': type(model).__name__}
