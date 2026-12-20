"""Shared benchmark training loop for the generator's method variants.

The ``method`` label selects a backbone and a set of training terms (see ``benchmark/registry.py``): m1 and m7 use
the barycentric-residual MLP, m2 and m8 the potential-curl MLP, m9 and m10 the one-dimensional DiT backbone.  m1, m2
and m9 train with the population terms (MMD and the transport term ``w2``) only; m7 adds the drifting-field loss;
m8 and m10 add the drifting-field loss and the downhill potential term.
"""
from __future__ import annotations

import copy
import time
from typing import Callable, Optional

import numpy as np
import torch
import torch.optim as optim

from cellworldmodel.benchmark.common_metrics import mmd2_unbiased_multi_sigma, sinkhorn_w2
from cellworldmodel.model.pc_celldrift_bench import downhill_loss
from cellworldmodel.training.drift_loss import (
    drift_stopgrad_loss_from_raw,
    median_heuristic_temperatures,
    normalize_features,
)
from cellworldmodel.training.loss_balancer import (
    LossComponent,
    build_loss_balancer,
    select_gradnorm_params,
)
from cellworldmodel.training.transition_sampler import TimepointTransitionSampler
from cellworldmodel.training.composition import two_hop_clouds, valid_two_hop_paths


@torch.no_grad()
def entropic_ot_plan(x: torch.Tensor, y: torch.Tensor, epsilon: float = 0.05,
                     num_iters: int = 100) -> torch.Tensor:
    """Balanced entropic OT plan between two mini-batches (log-domain Sinkhorn).

    Used for OT-coupled pairing: the plan is computed without gradients
    and only supplies barycentric pairing targets, mirroring how OT-CFM uses
    mini-batch couplings to reduce target variance.
    """
    n, m = x.shape[0], y.shape[0]
    cost = torch.cdist(x, y) ** 2
    cost = cost / cost.mean().clamp_min(1e-12)
    log_a = torch.full((n,), -float(np.log(n)), device=x.device, dtype=x.dtype)
    log_b = torch.full((m,), -float(np.log(m)), device=x.device, dtype=x.dtype)
    f = torch.zeros(n, device=x.device, dtype=x.dtype)
    g = torch.zeros(m, device=x.device, dtype=x.dtype)
    mk = -cost / epsilon
    for _ in range(num_iters):
        f = epsilon * (log_a - torch.logsumexp(mk + g[None, :] / epsilon, dim=1))
        g = epsilon * (log_b - torch.logsumexp(mk + f[:, None] / epsilon, dim=0))
    return torch.exp(mk + (f[:, None] + g[None, :]) / epsilon)


def build_optimizer(model, cfg: dict, extra_params=None):
    optimizer_name = cfg.get("optimizer", "adam")
    params = list(model.parameters())
    if extra_params is not None:
        params.extend(list(extra_params))
    if optimizer_name == "adam":
        return optim.Adam(params, lr=cfg["lr"])
    if optimizer_name == "adamw":
        return optim.AdamW(
            params,
            lr=cfg["lr"],
            betas=(0.9, 0.95),
            weight_decay=float(cfg.get("weight_decay", 0.01)),
        )
    raise ValueError(f"Unknown optimizer={optimizer_name!r}")


def build_scheduler(opt, cfg: dict, epochs: int):
    if cfg.get("lr_schedule") != "warmup_cosine":
        return None
    warmup_steps = max(1, int(round(float(cfg.get("warmup_frac", 0.05)) * epochs)))
    total_steps = max(1, epochs)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if total_steps <= warmup_steps:
            return 1.0
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        return 0.5 * (1.0 + np.cos(np.pi * progress))

    return optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)


def build_transition_pairs(timepoints: list[float], endpoint_prob=None):
    transition_pairs = [(s, t) for i, s in enumerate(timepoints) for t in timepoints[i + 1:]]
    if len(transition_pairs) < 2:
        raise ValueError(
            f"multi_delta requires >=2 transition pairs, got {len(transition_pairs)} "
            f"from timepoints={timepoints}"
        )
    transition_probs = None
    if endpoint_prob is not None:
        endpoint_prob = float(endpoint_prob)
        if not (0.0 < endpoint_prob < 1.0):
            raise ValueError(f"md_endpoint_prob must be in (0,1), got {endpoint_prob}")
        endpoint_pair = (timepoints[0], timepoints[-1])
        if endpoint_pair not in transition_pairs:
            raise ValueError(f"Endpoint pair {endpoint_pair} not in transition_pairs={transition_pairs}")
        transition_probs = np.full(len(transition_pairs), (1.0 - endpoint_prob) / (len(transition_pairs) - 1))
        transition_probs[transition_pairs.index(endpoint_pair)] = endpoint_prob
    return transition_pairs, transition_probs


def _adapter_mass_ratio(adapter, source_t: float, target_t: float) -> float | None:
    masses = getattr(adapter, "population_mass_by_t", None)
    if not masses:
        return None
    source_t = float(source_t)
    target_t = float(target_t)
    if source_t not in masses or target_t not in masses:
        return None
    source_mass = float(masses[source_t])
    target_mass = float(masses[target_t])
    if source_mass <= 0 or target_mass <= 0:
        raise ValueError("population masses must be positive")
    return target_mass / source_mass


def _set_growth_head_only(model, enabled: bool) -> None:
    growth_head = getattr(model, "growth_head", None)
    if growth_head is None:
        raise ValueError("growth-head warmup requires model.growth_head")
    for param in model.parameters():
        param.requires_grad_(not enabled)
    for param in growth_head.parameters():
        param.requires_grad_(True)


def train_method(
    method: str,
    adapter,
    model,
    device,
    cfg: dict,
    epochs: int,
    seed: int,
    log_every: int = 50,
    log_callback: Optional[Callable[[dict], None]] = None,
    sampler: TimepointTransitionSampler | None = None,
    validation_callback: Optional[Callable[[int], dict]] = None,
    validation_every: int | None = None,
    validation_metric: str = "val_w2_mean",
    early_stopping_patience: int | None = None,
    early_stopping_min_delta: float = 0.0,
    restore_best_validation: bool = True,
    checkpoint_callback: Optional[Callable[[int, object, dict], None]] = None,
    checkpoint_every: int | None = None,
    checkpoint_updates: list[int] | None = None,
    selection_start_update: int = 0,
    clone_supervision=None,
    selection_constraint: dict | None = None,
    stop_after_update: int | None = None,
    resume=None,
) -> list[dict]:
    """Unified training loop for the methods m1, m2, m7, m8, m9 and m10 (see the module docstring).

    ``stop_after_update`` (opt-in, default None) ends the loop right after update N and its checkpoint callback,
    for fixed-budget probes that only score the raw state at N; the selected-best restore then runs as usual.

    ``selection_start_update`` (opt-in, default 0) excludes validations after fewer
    updates from checkpoint selection and early stopping: they are logged with
    ``selection_eligible: False`` and neither improve the best state nor count
    toward the patience.

    ``selection_constraint`` (opt-in, default None) = {"metric": key, "max": value}: a
    validation can become the best state only if ``val_info[key] <= value``; every
    validation is logged with ``selection_feasible``.  When none is feasible no best
    state exists and the final weights are kept.

    ``cfg["trainable_scope"] == "output_adapter"`` (opt-in) trains only the model's
    output adapter (model/output_adapter.py); every other parameter is frozen, so the
    optimizer (which receives all parameters) never updates it.

    ``cfg["lambda_clone"] > 0`` (opt-in, needs ``clone_supervision``) adds the fixed-weight
    lineage term ``lambda_clone * clone energy score`` (training/clone_supervision.py) outside the
    loss balancer; its minibatches and model noise come from their own seeded generators, so the
    population batches and noise are the same as without it.

    ``cfg["lambda_psrc"] > 0`` (opt-in) adds the fixed-weight lineage-free term ``lambda_psrc *
    mean per-source energy score`` (training/source_ot.py) outside the loss balancer: the update's
    own samples of each source against that source's entropic OT conditional over the update's
    targets; no extra batches or noise (the permutation control has its own numpy generator).
    With ``cfg["psrc_targets"]`` (opt-in) the conditionals are precomputed per training source
    (training/source_ot.load_source_targets) and looked up by the sampler's source positions.

    ``resume`` (opt-in, default None; training/resume.ResumeControl) makes the run resumable: the state file, if it
    exists, is loaded after the setup (signature checked) and the loop continues at its update; after an update that
    ends the segment (wall-clock or update budget) of an unfinished run the full state is written and
    ``TrainingSuspended`` is raised before any end-of-run step.  Without it nothing below changes.
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    history = []
    model.train()

    lambda_comp = float(cfg.get("lambda_comp", 0.0))
    if not np.isfinite(lambda_comp) or lambda_comp < 0:
        raise ValueError("lambda_comp must be finite and non-negative")
    if lambda_comp > 0:
        if sampler is None:
            raise ValueError("Composition regularization requires a timepoint training sampler")
        composition_paths = valid_two_hop_paths(sampler)
        if not composition_paths:
            raise ValueError("No two-hop path has all three edges in training transitions")
        composition_rng = np.random.default_rng(seed + 170901)
        composition_devices = [torch.device(device).index or torch.cuda.current_device()] if torch.device(device).type == "cuda" else []
        print(f"[{method}] lambda_comp={lambda_comp}; paths={composition_paths}")

    lambda_clone = float(cfg.get("lambda_clone", 0.0) or 0.0)
    if not np.isfinite(lambda_clone) or lambda_clone < 0:
        raise ValueError("lambda_clone must be finite and non-negative")
    if lambda_clone > 0:
        from cellworldmodel.training.clone_supervision import CloneBatchSampler, clone_supervision_loss

        if clone_supervision is None:
            raise ValueError("lambda_clone > 0 requires clone supervision data")
        source_times = [float(t) for t in cfg.get("clone_source_times", (2.0,))]
        clone_samplers = []
        for index, source_time in enumerate(source_times):
            size = int(cfg["clone_batch_size"]) if index == 0 else int(cfg["clone_extra_batch_size"])
            clone_samplers.append((f"s{source_time:g}", CloneBatchSampler(
                clone_supervision, source_time, size, int(cfg["clone_max_descendants"]), device)))
        # One generator per source-time family, so adding a family leaves the first family's stream unchanged.
        clone_rngs = [np.random.default_rng(seed + 240917 + 7 * index) for index in range(len(source_times))]
        clone_std = torch.from_numpy(np.asarray(adapter.metric_std, dtype=np.float64).reshape(-1)).to(device)
        clone_devices = [torch.device(device).index or torch.cuda.current_device()] if torch.device(device).type == "cuda" else []
        print(f"[{method}] lambda_clone={lambda_clone}; families="
              f"{[(name, s.batch_size) for name, s in clone_samplers]}; counts={clone_supervision.counts}")

    ema_model = None
    ema_decay = cfg.get("ema_decay")
    if ema_decay is not None:
        ema_decay = float(ema_decay)
        ema_model = copy.deepcopy(model).to(device)
        ema_model.eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)

    train_batch = None if sampler is not None else adapter.get_transition(split="train")
    delta = None if train_batch is None else train_batch.delta
    dim = sampler.dim if sampler is not None else adapter.dim
    use_drift = method in ("m7", "m8", "m10")
    use_down = method in ("m8", "m10")
    dropped = set(cfg.get("drop_loss_terms", ()))
    if cfg.get("wdit_disable_potential", False):
        dropped.add("downhill")
        use_down = False
    if "drift" in dropped:
        cfg["lambda_drift"] = 0.0
    if "downhill" in dropped:
        cfg["lambda_down"] = 0.0
    # Keep loss diagnostics and their random draws when only the objective is ablated.
    optimize_drift = use_drift and "drift" not in dropped
    optimize_down = use_down and "downhill" not in dropped
    growth_mode = str(cfg.get("growth_mode", "frozen"))
    if growth_mode not in {"none", "frozen", "learned"}:
        raise ValueError(f"Unknown growth_mode={growth_mode!r}")
    use_learned_growth = growth_mode == "learned"
    if use_learned_growth and getattr(model, "growth_head", None) is None:
        raise ValueError("growth_mode='learned' requires a model with growth_head enabled")
    lambda_mass = float(cfg.get("lambda_mass", 0.0) or 0.0)
    use_mass_loss = use_learned_growth and lambda_mass > 0.0
    growth_warmup_epochs = int(cfg.get("growth_head_warmup_epochs", 0) or 0)
    if growth_warmup_epochs < 0:
        raise ValueError("growth_head_warmup_epochs must be non-negative")
    if growth_warmup_epochs > 0 and not use_learned_growth:
        raise ValueError("growth-head warmup requires growth_mode='learned'")
    component_names = ["mmd", "w2"]
    if float(cfg.get("lambda_otpair", 0.0) or 0.0) > 0.0:
        component_names.append("otpair")   # must be registered for named balancers
    if float(cfg.get("lambda_kinetic", 0.0) or 0.0) > 0.0:
        component_names.append("kinetic")
    if optimize_drift:
        component_names.append("drift")
    if optimize_down:
        component_names.append("down")
    if use_mass_loss:
        component_names.append("mass")
    loss_balancer = build_loss_balancer(cfg, component_names, seed=seed).to(device)
    if growth_warmup_epochs > 0:
        _set_growth_head_only(model, True)
        print(f"[{method}] growth-head-only warmup for {growth_warmup_epochs} epochs")
    trainable_scope = cfg.get("trainable_scope")
    if trainable_scope is not None:
        if trainable_scope != "output_adapter":
            raise ValueError(f"Unknown trainable_scope={trainable_scope!r}")
        if getattr(model, "output_adapter", None) is None:
            raise ValueError("trainable_scope='output_adapter' needs a model with an output adapter")
        if growth_warmup_epochs > 0:
            raise ValueError("trainable_scope and the growth-head warmup cannot be combined")
        for name, param in model.named_parameters():
            param.requires_grad_(name.startswith("output_adapter."))
        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[{method}] trainable scope output_adapter: {n_trainable} parameters, the rest frozen")
    if selection_constraint is not None:
        constraint_metric = str(selection_constraint["metric"])
        constraint_max = float(selection_constraint["max"])
        if not np.isfinite(constraint_max):
            raise ValueError("selection_constraint max must be finite")
        print(f"[{method}] selection constraint: {constraint_metric} <= {constraint_max}")
    opt = build_optimizer(model, cfg, extra_params=loss_balancer.parameters())
    scheduler = build_scheduler(opt, cfg, epochs)
    gradnorm_params = (
        select_gradnorm_params(model) if loss_balancer.requires_model_params else None
    )
    print(f"[{method}] loss_balancer={cfg.get('loss_balancer', 'fixed')} components={component_names}")
    use_validation = validation_callback is not None and validation_every is not None and int(validation_every) > 0
    validation_every = int(validation_every or 0)
    best_validation_metric = float("inf")
    best_validation_state = None
    best_validation_info: dict | None = None
    latest_validation_info: dict | None = None
    epochs_since_validation_improvement = 0
    checkpoint_every = int(checkpoint_every or 0)
    checkpoint_updates = set(checkpoint_updates or ())
    if any(step <= 0 or step > epochs for step in checkpoint_updates):
        raise ValueError("Checkpoint updates must be positive and within the training budget")
    if checkpoint_updates and checkpoint_callback is None:
        raise ValueError("Exact checkpoint updates require a checkpoint callback")
    final_curve_update = max(checkpoint_updates, default=0)
    if stop_after_update is not None and not 0 < int(stop_after_update) <= epochs:
        raise ValueError("stop_after_update must be positive and within the training budget")
    selection_stopped = False
    if use_validation:
        print(
            f"[{method}] validation every {validation_every} epochs; "
            f"metric={validation_metric}; patience={early_stopping_patience}"
        )

    sampler_mode = sampler is not None
    multi_delta = bool(cfg.get("multi_delta", False))
    if sampler_mode:
        print(f"[{method}] sampler training: {len(sampler.pairs)} transitions = {sampler.pairs}")
        if sampler.pair_probs is not None:
            print(f"[{method}] sampler transition probabilities = {[round(float(p), 4) for p in sampler.pair_probs]}")
        transition_pairs = []
        transition_probs = None
    elif multi_delta:
        transition_pairs, transition_probs = build_transition_pairs(
            list(adapter.timepoints), cfg.get("md_endpoint_prob")
        )
        print(f"[{method}] multi-Δ training: {len(transition_pairs)} transitions = {transition_pairs}")
        if transition_probs is not None:
            print(f"[{method}] multi-Δ transition probabilities = {[round(float(p), 4) for p in transition_probs]}")
    else:
        transition_pairs = []
        transition_probs = None

    feature_stats = None
    if use_drift:
        target_ref = sampler.reference_target(split="train").to(device) if sampler_mode else train_batch.target.to(device)
        _, scale, mean, std = normalize_features(target_ref)
        feature_stats = {"mean": mean, "std": std, "scale": scale}
        with torch.no_grad():
            phi_ref = (target_ref - mean) / std * scale
            taus = median_heuristic_temperatures(phi_ref[:1024], multipliers=(0.2, 0.5, 1.5))
        print(f"[{method}] Drift τ (median-heuristic) = {[f'{t:.3f}' for t in taus]}")
    else:
        taus = (0.02, 0.05, 0.2)

    # Opt-in energy transport term: it needs the source-major block size and its coordinates.
    transport_kwargs = {}
    if cfg.get("transport_objective", "legacy") == "energy":
        from cellworldmodel.training.transport_objective import energy_coordinate_std

        coordinate_std = energy_coordinate_std(cfg, adapter, sampler)
        transport_kwargs = {"samples_per_source": int(cfg["K"]),
                            "coordinate_std": None if coordinate_std is None else coordinate_std.to(device)}
        print(f"[{method}] transport objective: unbiased energy distance, "
              f"coordinates={cfg.get('transport_energy_coordinates', 'standardized')}, "
              f"same-source pairs excluded (K={int(cfg['K'])})")
        # Opt-in learned metric: a fixed (k, dim) map applied after the standardization; absent from cfg unless
        # --transport-energy-metric was given, and then nothing else in the loop changes.
        if cfg.get("transport_energy_metric") is not None:
            from cellworldmodel.training.transport_objective import load_energy_metric

            metric, digest = load_energy_metric(cfg["transport_energy_metric"], adapter.dim,
                                                cfg.get("transport_energy_metric_sha256"))
            transport_kwargs["metric_transform"] = metric.to(device)
            print(f"[{method}] energy metric: {cfg['transport_energy_metric']} sha256={digest[:12]} "
                  f"shape={tuple(metric.shape)}")
    elif cfg.get("transport_energy_metric") is not None:
        raise ValueError("transport_energy_metric needs transport_objective='energy'")

    # Opt-in lineage-free per-source term (training/source_ot.py): off unless lambda_psrc > 0, and then it uses the
    # minibatch's own samples, sources and targets, so the population batches and noise are unchanged.
    lambda_psrc = float(cfg.get("lambda_psrc", 0.0) or 0.0)
    if not np.isfinite(lambda_psrc) or lambda_psrc < 0:
        raise ValueError("lambda_psrc must be finite and non-negative")
    psrc_targets = None
    if lambda_psrc > 0 and cfg.get("psrc_targets") is not None:
        # Opt-in: precomputed per-source conditionals (cfg["psrc_targets"] = {"path", "sha256"}) replace the
        # minibatch OT; the same estimator scores the update's samples against the table's target cells.
        from cellworldmodel.training.source_ot import PERMUTE_SEED_OFFSET, load_source_targets, source_targets_loss
        from cellworldmodel.training.transport_objective import energy_coordinate_std

        if sampler is None:
            raise ValueError("psrc_targets needs the per-timepoint transition sampler")
        psrc_targets = load_source_targets(cfg["psrc_targets"]["path"], adapter, sampler, device,
                                           expected_sha256=cfg["psrc_targets"].get("sha256"))
        psrc_permute = bool(cfg.get("psrc_permute", False))
        psrc_std = transport_kwargs.get("coordinate_std")
        if psrc_std is None:
            psrc_std = energy_coordinate_std(cfg, adapter, sampler)
            psrc_std = None if psrc_std is None else psrc_std.to(device)
        psrc_rng = np.random.default_rng(seed + PERMUTE_SEED_OFFSET) if psrc_permute else None
        print(f"[{method}] lambda_psrc={lambda_psrc}; precomputed per-source targets {psrc_targets.path} "
              f"sha256={psrc_targets.sha256[:12]} permute={psrc_permute} tables={psrc_targets.summary}")
    elif lambda_psrc > 0:
        from cellworldmodel.training.source_ot import (PERMUTE_SEED_OFFSET, check_source_ot_cfg, source_ot_loss)
        from cellworldmodel.training.transport_objective import energy_coordinate_std

        psrc_settings = check_source_ot_cfg(cfg)
        psrc_std = transport_kwargs.get("coordinate_std")
        if psrc_std is None:
            psrc_std = energy_coordinate_std(cfg, adapter, sampler)
            psrc_std = None if psrc_std is None else psrc_std.to(device)
        psrc_rng = np.random.default_rng(seed + PERMUTE_SEED_OFFSET) if psrc_settings["psrc_permute"] else None
        print(f"[{method}] lambda_psrc={lambda_psrc}; per-source OT settings={psrc_settings}")

    # Opt-in memory option (training/two_pass.py; cfg two_pass_backward_rows, absent by default): the update's model
    # calls go through a two-pass stand-in that evaluates them in row chunks and backpropagates per chunk.  It
    # computes the same function; it is refused for terms that read the model outside those calls.
    net = model
    if cfg.get("two_pass_backward_rows") is not None:
        from cellworldmodel.training.two_pass import TwoPassModel

        unsupported = [name for name, on in (
            ("learned growth", use_learned_growth),
            ("the W-DiT regularizers", float(cfg.get("lambda_wdit_a_fro", 0.0) or 0.0) > 0.0
             or float(cfg.get("lambda_wdit_curl", 0.0) or 0.0) > 0.0),
            ("clone supervision", lambda_clone > 0),
            ("a loss balancer that needs model gradients", bool(loss_balancer.requires_model_params)),
            ("actions", int(getattr(model, "action_dim", 0) or 0) > 0),
        ) if on]
        if unsupported:
            raise ValueError(f"two_pass_backward_rows does not support {', '.join(unsupported)}")
        net = TwoPassModel(model, int(cfg["two_pass_backward_rows"]))
        print(f"[{method}] two-pass backward: {net.rows} model rows per chunk")

    start_update = 0
    if resume is not None:
        from cellworldmodel.training.resume import (balancer_state, capture_rng, restore_balancer, restore_rng,
                                                    sampler_fingerprint, signature_digest)

        call_start = time.time()
        resume_generators = {"sampler": rng}
        if lambda_comp > 0:
            resume_generators["composition"] = composition_rng
        if lambda_clone > 0:
            resume_generators["clone"] = clone_rngs
        if lambda_psrc > 0:
            resume_generators["psrc"] = psrc_rng
        resume_signature = {**resume.signature, "train_method": {
            "method": method, "epochs": int(epochs), "seed": int(seed), "log_every": int(log_every),
            "validation": [bool(use_validation), validation_every, validation_metric, early_stopping_patience,
                           float(early_stopping_min_delta), bool(restore_best_validation), int(selection_start_update),
                           selection_constraint],
            "checkpoints": [checkpoint_every, sorted(checkpoint_updates), stop_after_update],
            "components": component_names, "cfg": cfg, "sampler": sampler_fingerprint(sampler),
            "parameters": [[name, list(p.shape)] for name, p in model.named_parameters()],
            "taus": [float(t) for t in taus], "two_pass": net is not model, "ema": ema_model is not None}}
        state = resume.load(resume_signature)
        if state is not None:
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["optimizer"])
            if scheduler is not None:
                scheduler.load_state_dict(state["scheduler"])
            restore_balancer(loss_balancer, state["loss_balancer"])
            if ema_model is not None:
                ema_model.load_state_dict(state["ema"])
            selection = state["selection"]
            best_validation_metric = selection["best_validation_metric"]
            best_validation_state = selection["best_validation_state"]
            best_validation_info = selection["best_validation_info"]
            latest_validation_info = selection["latest_validation_info"]
            epochs_since_validation_improvement = selection["epochs_since_validation_improvement"]
            selection_stopped = selection["selection_stopped"]
            history = list(state["history"])
            start_update = int(state["next_update"])
            if growth_warmup_epochs > 0 and start_update > growth_warmup_epochs:
                _set_growth_head_only(model, False)
            restore_rng(state["rng"], device, resume_generators)
            print(f"[{method}] resumed at update {start_update} of {epochs} from {resume.path}")
        resume.start_update = start_update

    for ep in range(start_update, epochs):
        if growth_warmup_epochs > 0 and ep == growth_warmup_epochs:
            _set_growth_head_only(model, False)
            print(f"[{method}] unfreezing full model after growth warmup")
        if sampler_mode:
            batch = sampler.sample_train_batch(cfg["batch_size"], rng)
            src_t = batch.source_t
            tgt_t = batch.target_t
            step_delta = batch.delta
            src = batch.source.to(device)
            tgt = batch.target.to(device)
        elif multi_delta:
            if transition_probs is None:
                pair_idx = int(rng.integers(len(transition_pairs)))
            else:
                pair_idx = int(rng.choice(len(transition_pairs), p=transition_probs))
            src_t, tgt_t = transition_pairs[pair_idx]
            step_delta = float(tgt_t) - float(src_t)
            src = adapter.sample_source_batch(
                cfg["batch_size"], split="train", source_t=src_t, rng=rng
            ).to(device)
            tgt = adapter.sample_target_batch(
                cfg["batch_size"], target_t=tgt_t, rng=rng
            ).to(device)
        else:
            src_t = None
            tgt_t = None
            src = adapter.sample_source_batch(cfg["batch_size"], split="train", rng=rng).to(device)
            tgt = adapter.sample_target_batch(cfg["batch_size"], rng=rng).to(device)
            step_delta = delta
        eps = torch.randn(src.shape[0], cfg["K"], dim, device=device)
        delta_t = torch.full((src.shape[0],), step_delta, device=device, dtype=src.dtype)

        z_hat = net(src, delta_t, eps)
        z_hat_flat = z_hat.reshape(-1, dim)

        loss_mmd = mmd2_unbiased_multi_sigma(z_hat_flat, tgt)
        info = {"mmd2": float(loss_mmd.item())}
        pred_weight = None
        predicted_mass = None
        predicted_log_mass = None
        target_mass_ratio = None
        if use_learned_growth:
            predicted_log_mass = model.compute_log_mass(src, delta_t)
            predicted_mass = torch.exp(predicted_log_mass)
            pred_weight = predicted_mass.repeat_interleave(cfg["K"])
            info["growth_mass_min"] = float(predicted_mass.min().item())
            info["growth_mass_max"] = float(predicted_mass.max().item())
            info["growth_mass_mean"] = float(predicted_mass.mean().item())
            if sampler_mode:
                target_mass_ratio = batch.target_mass_ratio
            else:
                source_time = src_t if multi_delta else train_batch.source_time
                target_time = tgt_t if multi_delta else train_batch.target_time
                target_mass_ratio = _adapter_mass_ratio(adapter, source_time, target_time)
        elif growth_mode == "frozen" and sampler_mode and batch.source_weight is not None:
            pred_weight = batch.source_weight.to(device=device, dtype=z_hat_flat.dtype).repeat_interleave(cfg["K"])
            info["growth_weight_min"] = float(batch.source_weight.min().item())
            info["growth_weight_max"] = float(batch.source_weight.max().item())
            info["growth_weight_mean"] = float(batch.source_weight.float().mean().item())
        if cfg.get("transport_objective", "legacy") == "legacy":
            loss_w2 = sinkhorn_w2(
                z_hat_flat,
                tgt,
                epsilon=cfg["sinkhorn_eps"],
                num_iters=50,
                weight_x=pred_weight,
            )
        else:
            from cellworldmodel.training.transport_objective import training_transport

            loss_w2 = training_transport(z_hat_flat, tgt, cfg, weight_x=pred_weight, **transport_kwargs)
        info["w2_approx"] = float(loss_w2.item())
        components = [
            LossComponent("mmd", loss_mmd, float(cfg["lambda_mmd"])),
            LossComponent("w2", loss_w2, float(cfg["lambda_w2"])),
        ]
        # OT-coupled pairing: a detached mini-batch OT plan supplies a
        # barycentric target per source; the model's mean prediction regresses
        # onto it. Ports OT-CFM's variance-reduction mechanism into the
        # one-step operator. Off unless lambda_otpair > 0 (bitwise-identical
        # training otherwise).
        lambda_otpair = float(cfg.get("lambda_otpair", 0.0) or 0.0)
        if lambda_otpair > 0.0:
            plan = entropic_ot_plan(src, tgt,
                                    epsilon=float(cfg.get("otpair_eps", 0.05)),
                                    num_iters=int(cfg.get("otpair_iters", 50)))
            bary = (plan @ tgt) / plan.sum(dim=1, keepdim=True).clamp_min(1e-12)
            z_mean = z_hat.mean(dim=1)
            loss_otpair = ((z_mean - bary) ** 2).sum(dim=1).mean()
            info["otpair"] = float(loss_otpair.item())
            components.append(LossComponent("otpair", loss_otpair, lambda_otpair))
        # Kinetic regularizer: penalize the squared
        # deterministic displacement, favoring straight transport paths. Uses
        # the K-sample mean so the stochastic-spread head is not shrunk.
        lambda_kinetic = float(cfg.get("lambda_kinetic", 0.0) or 0.0)
        if lambda_kinetic > 0.0:
            loss_kin = ((z_hat.mean(dim=1) - src) ** 2).sum(dim=1).mean()
            info["kinetic"] = float(loss_kin.item())
            components.append(LossComponent("kinetic", loss_kin, lambda_kinetic))
        if use_mass_loss:
            if target_mass_ratio is None:
                raise ValueError(
                    "lambda_mass > 0 requires validated population_mass_by_t; "
                    "do not infer absolute mass from equal-sized mini-batches"
                )
            target_ratio = torch.as_tensor(
                target_mass_ratio,
                device=device,
                dtype=predicted_mass.dtype,
            )
            loss_mass = (predicted_mass.mean() - target_ratio).square()
            components.append(LossComponent("mass", loss_mass, lambda_mass))
            info["mass_loss"] = float(loss_mass.item())
            info["target_mass_ratio"] = float(target_mass_ratio)

        if use_drift:
            drift_pos_ratio = cfg.get("drift_pos_ratio")
            if drift_pos_ratio is None:
                tgt_drift = tgt
            else:
                n_drift_pos = max(1, int(round(float(drift_pos_ratio) * z_hat_flat.shape[0])))
                tgt_drift = adapter.sample_target_batch(
                    n_drift_pos, target_t=tgt_t if multi_delta else None, rng=rng
                ).to(device)
            loss_drift, drift_info = drift_stopgrad_loss_from_raw(
                z_gen=z_hat_flat,
                z_pos=tgt_drift,
                z_neg=None,
                temperatures=taus,
                normalize_features_first=True,
                feature_stats=feature_stats,
                balance_sample_counts=bool(cfg.get("drift_balance_sample_counts", False)),
            )
            if optimize_drift:
                components.append(LossComponent("drift", loss_drift, float(cfg["lambda_drift"])))
            info["drift_loss"] = drift_info["loss_value"]
            info["drift_norm"] = drift_info["drift_norm"]
            info["drift_n_pos"] = int(tgt_drift.shape[0])
            info["drift_n_neg"] = int(z_hat_flat.shape[0])

        if use_down:
            # Downhill term on a representative endpoint z_det.  With the Waddington-DiT generator (waddington_dit),
            # predict_mean returns z_det = z + alpha(delta) * det with the deterministic residual det evaluated with
            # create_graph=False and detach_eval=True, so no gradient flows back through det; it ignores n_mc and
            # antithetic and uses the zero-noise representative, so down_n_mc and down_antithetic have no effect.
            # The gradient of loss_down still reaches more than the potential head: U(src) and U(z_det) are
            # computed by the same feature backbone that produces the transition samples, and the time gate
            # alpha(delta) in z_det is not detached, so its parameter is updated through U(z_det).  (Other
            # generators keep their own predict_mean, e.g. a Monte Carlo mean over n_mc noise draws.)
            if method == "m10":
                z_det = net.predict_mean(
                    src,
                    delta_t,
                    n_mc=int(cfg.get("down_n_mc", 32)),
                    antithetic=bool(cfg.get("down_antithetic", False)),
                )
            else:
                z_det = net.predict_mean(src, delta_t)
            loss_down = downhill_loss(net, src, z_det, delta_t)
            if optimize_down:
                components.append(LossComponent("down", loss_down, float(cfg["lambda_down"])))
            info["down_loss"] = float(loss_down.item())

        loss, balance_info = loss_balancer.combine(
            components,
            step=ep,
            model_params=gradnorm_params,
        )
        info.update(balance_info)

        if lambda_comp > 0:
            start, middle, end = composition_paths[int(composition_rng.integers(len(composition_paths)))]
            comp_source = sampler.sample_population(start, "train", cfg["batch_size"], composition_rng).to(device)
            # Isolate all extra noise and median-kernel sampling from the main training RNG stream.
            with torch.random.fork_rng(devices=composition_devices):
                torch.manual_seed(seed + 170903 + ep)
                direct, composed = two_hop_clouds(net, comp_source, middle - start, end - middle, cfg["K"])
                loss_comp = mmd2_unbiased_multi_sigma(composed, direct)
            loss = loss + lambda_comp * loss_comp
            info.update(composition_mmd2=float(loss_comp.detach()),
                        composition_path=[start, middle, end], lambda_comp=lambda_comp)

        if lambda_clone > 0:
            # Sum of the per-family mean energy scores: an added source-time family adds its own term and
            # leaves the first family's weight, minibatches and noise unchanged.
            loss_clone = None
            for index, ((name, clone_sampler), clone_rng) in enumerate(zip(clone_samplers, clone_rngs)):
                value, clone_info = clone_supervision_loss(
                    model, [(name, clone_sampler)], clone_rng, cfg, clone_std,
                    torch_seed=seed + 240919 + 1009 * ep + 17 * index, devices=clone_devices)
                info[f"clone_es_{name}"] = clone_info[f"clone_es_{name}"]
                loss_clone = value if loss_clone is None else loss_clone + value
            info["clone_es"] = float(loss_clone.detach().item())
            loss = loss + lambda_clone * loss_clone
            info["lambda_clone"] = lambda_clone

        if lambda_psrc > 0 and psrc_targets is not None:
            loss_psrc, psrc_info = source_targets_loss(z_hat, batch.source_index, src_t, tgt_t, psrc_targets,
                                                       psrc_std, psrc_permute, psrc_rng)
            loss = loss + lambda_psrc * loss_psrc
            info.update(psrc_info)
            info["lambda_psrc"] = lambda_psrc
        elif lambda_psrc > 0:
            loss_psrc, psrc_info = source_ot_loss(z_hat, src, tgt, psrc_settings, psrc_std, psrc_rng)
            loss = loss + lambda_psrc * loss_psrc
            info.update(psrc_info)
            info["lambda_psrc"] = lambda_psrc

        if hasattr(model, "waddington_regularization"):
            lambda_a = float(cfg.get("lambda_wdit_a_fro", 0.0) or 0.0)
            lambda_curl = float(cfg.get("lambda_wdit_curl", 0.0) or 0.0)
            if lambda_a > 0.0 or lambda_curl > 0.0:
                reg_info = model.waddington_regularization(src, delta_t)
                if lambda_a > 0.0:
                    loss = loss + lambda_a * reg_info["wdit_a_fro"]
                    info["wdit_a_fro"] = float(reg_info["wdit_a_fro"].item())
                if lambda_curl > 0.0:
                    loss = loss + lambda_curl * reg_info["wdit_curl_sq"]
                    info["wdit_curl_sq"] = float(reg_info["wdit_curl_sq"].item())

        if use_learned_growth and hasattr(model, "growth_regularization"):
            lambda_growth_energy = float(cfg.get("lambda_growth_energy", 0.0) or 0.0)
            lambda_growth_logvar = float(cfg.get("lambda_growth_logvar", 0.0) or 0.0)
            lambda_growth_gauge = float(cfg.get("lambda_growth_gauge", 0.0) or 0.0)
            if (
                lambda_growth_energy > 0.0
                or lambda_growth_logvar > 0.0
                or (lambda_growth_gauge > 0.0 and target_mass_ratio is None)
            ):
                growth_reg = model.growth_regularization(
                    src,
                    delta_t,
                    log_mass=predicted_log_mass,
                )
                if lambda_growth_energy > 0.0:
                    loss = loss + lambda_growth_energy * growth_reg["growth_energy"]
                    info["growth_energy"] = float(growth_reg["growth_energy"].item())
                if lambda_growth_logvar > 0.0:
                    loss = loss + lambda_growth_logvar * growth_reg["growth_logvar"]
                    info["growth_logvar"] = float(growth_reg["growth_logvar"].item())
                if lambda_growth_gauge > 0.0 and target_mass_ratio is None:
                    loss = loss + lambda_growth_gauge * growth_reg["growth_gauge"]
                    info["growth_gauge"] = float(growth_reg["growth_gauge"].item())

        opt.zero_grad()
        loss.backward()
        if net is not model:
            net.backward()
        if cfg["grad_clip"]:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg["grad_clip"])
        opt.step()
        if scheduler is not None:
            scheduler.step()
        if ema_model is not None:
            with torch.no_grad():
                for ema_p, model_p in zip(ema_model.parameters(), model.parameters()):
                    ema_p.data.mul_(ema_decay).add_(model_p.data, alpha=1.0 - ema_decay)
                for ema_b, model_b in zip(ema_model.buffers(), model.buffers()):
                    ema_b.data.copy_(model_b.data)

        if ep % log_every == 0 or ep == epochs - 1:
            info["epoch"] = ep
            info["loss"] = float(loss.item())
            info["lr"] = float(opt.param_groups[0]["lr"])
            if multi_delta or sampler_mode:
                info["src_t"] = float(src_t)
                info["tgt_t"] = float(tgt_t)
                info["delta"] = float(step_delta)
            history.append(info)
            parts = [f"loss={info['loss']:.4f}", f"mmd²={info['mmd2']:.4f}", f"w2≈{info['w2_approx']:.4f}"]
            if multi_delta or sampler_mode:
                parts.insert(0, f"({src_t}→{tgt_t} Δ={step_delta})")
            if "drift_loss" in info:
                parts.append(f"drift={info['drift_loss']:.4f}")
            if "down_loss" in info:
                parts.append(f"down={info['down_loss']:.4f}")
            if "mass_loss" in info:
                parts.append(f"mass={info['mass_loss']:.4f}")
            if "composition_mmd2" in info:
                parts.append(f"comp_mmd2={info['composition_mmd2']:.6f}")
            if "clone_es" in info:
                parts.append(f"clone_es={info['clone_es']:.4f}")
            if "psrc_es" in info and "psrc_ot_iters" in info:
                parts.append(f"psrc_es={info['psrc_es']:.4f} ot_iters={info['psrc_ot_iters']}")
            elif "psrc_es" in info:
                parts.append(f"psrc_es={info['psrc_es']:.4f} {info['psrc_transition']}")
            print(f"[{method} ep {ep:4d}] " + "  ".join(parts))
            if log_callback is not None:
                log_callback(dict(info))

        if use_validation and ((ep + 1) % validation_every == 0 or ep == epochs - 1):
            was_training = model.training
            model.eval()
            with torch.no_grad():
                val_info = dict(validation_callback(ep))
            if was_training:
                model.train()
            val_metric = float(val_info[validation_metric])
            eligible = ep + 1 >= int(selection_start_update)
            feasible = True
            if selection_constraint is not None:
                feasible = float(val_info[constraint_metric]) <= constraint_max
            improved = (eligible and feasible and not selection_stopped
                        and val_metric < (best_validation_metric - float(early_stopping_min_delta)))
            event = {
                "event": "validation",
                "epoch": ep,
                **{k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in val_info.items()},
                "validation_metric": validation_metric,
                "improved": bool(improved),
            }
            if selection_start_update:
                event["selection_eligible"] = bool(eligible)
            if selection_constraint is not None:
                event["selection_feasible"] = bool(feasible)
            latest_validation_info = dict(event)
            history.append(event)
            print(
                f"[{method} ep {ep:4d}] val {validation_metric}={val_metric:.4f} "
                f"best={best_validation_metric:.4f} improved={improved}"
            )
            if log_callback is not None:
                log_callback(dict(event))
            if improved:
                best_validation_metric = val_metric
                epochs_since_validation_improvement = 0
                best_validation_state = copy.deepcopy(model.state_dict())
                best_validation_info = dict(event)
            elif eligible and not selection_stopped:
                epochs_since_validation_improvement += validation_every
                if (
                    early_stopping_patience is not None
                    and epochs_since_validation_improvement >= int(early_stopping_patience)
                ):
                    stop_info = {
                        "event": "early_stopping",
                        "epoch": ep,
                        "best_epoch": None if best_validation_info is None else int(best_validation_info["epoch"]),
                        "best_validation_metric": float(best_validation_metric),
                        "epochs_since_improvement": int(epochs_since_validation_improvement),
                    }
                    history.append(stop_info)
                    print(
                        f"[{method}] Early stopping at epoch {ep}; "
                        f"best epoch={stop_info['best_epoch']} "
                        f"{validation_metric}={best_validation_metric:.4f}"
                    )
                    if not checkpoint_updates:
                        break
                    selection_stopped = True
                    if ep + 1 < final_curve_update:
                        print(f"[{method}] Keeping selected best frozen; continuing to update {final_curve_update} for curve checkpoints")

        if checkpoint_callback is not None and (
            (ep + 1) in checkpoint_updates
            or (checkpoint_every > 0 and ((ep + 1) % checkpoint_every == 0 or ep == epochs - 1))
        ):
            checkpoint_info = {
                "event": "checkpoint",
                "epoch": ep,
                "epoch_1based": ep + 1,
                "latest_validation": latest_validation_info,
                "best_validation": best_validation_info,
            }
            checkpoint_callback(ep, model, checkpoint_info)

        if selection_stopped and ep + 1 >= final_curve_update:
            break
        if stop_after_update is not None and ep + 1 >= int(stop_after_update):
            history.append({"event": "stop_after_update", "epoch": ep, "update": ep + 1})
            print(f"[{method}] Stopping after update {ep + 1} (stop_after_update)")
            break
        if resume is not None and ep + 1 < epochs and resume.due(ep + 1 - start_update):
            if net is not model and net.calls:
                raise RuntimeError("two-pass backward left recorded calls at the end of an update")
            segment_s = time.time() - call_start
            print(f"[{method}] segment ends after update {ep + 1}; writing the resume state {resume.path}")
            resume.suspend({
                "signature": resume_signature, "signature_sha256": signature_digest(resume_signature),
                "next_update": ep + 1, "epochs": int(epochs),
                "model": model.state_dict(), "optimizer": opt.state_dict(),
                "scheduler": None if scheduler is None else scheduler.state_dict(),
                "loss_balancer": balancer_state(loss_balancer),
                "ema": None if ema_model is None else ema_model.state_dict(),
                "selection": {"best_validation_metric": best_validation_metric,
                              "best_validation_state": best_validation_state,
                              "best_validation_info": best_validation_info,
                              "latest_validation_info": latest_validation_info,
                              "epochs_since_validation_improvement": epochs_since_validation_improvement,
                              "selection_stopped": selection_stopped},
                "history": history, "rng": capture_rng(device, resume_generators),
                "train_s": resume.train_s_before() + segment_s,
                "segments": resume.segments_before() + [resume.segment_record(start_update, ep + 1, segment_s,
                                                                                finished=False)],
            }, epochs=epochs)

    if resume is not None:
        resume.stop_update = ep + 1 if epochs > start_update else start_update
        resume.segment_train_s = time.time() - call_start

    if ema_model is not None and cfg.get("eval_with_ema", True):
        model.load_state_dict(ema_model.state_dict())
        print(f"[{method}] Loaded EMA weights for evaluation (decay={ema_decay})")

    if use_validation and best_validation_state is not None:
        best_record = {
            "event": "best_validation",
            "epoch": int(best_validation_info["epoch"]) if best_validation_info is not None else None,
            "validation_metric": validation_metric,
            "best_validation_metric": float(best_validation_metric),
            "restored": bool(restore_best_validation),
        }
        history.append(best_record)
        if restore_best_validation:
            model.load_state_dict(best_validation_state)
            print(
                f"[{method}] Restored best validation weights from epoch "
                f"{best_record['epoch']} ({validation_metric}={best_validation_metric:.4f})"
            )

    return history
