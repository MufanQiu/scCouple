"""Regression cases for the provenance writer: missing, changed or retargeted inputs never yield a result file."""
import json
from pathlib import Path

import numpy as np
import pytest

from cellworldmodel.provenance.writer import (
    ProvenanceUnavailable, capture_adapter_run, capture_exported_inputs,
    capture_inputs, fingerprint_file, fingerprint_files, verify_fingerprints, write_results,
)


def exported(tmp_path):
    np.savez(tmp_path / "representations.npz", scvi128=np.arange(12).reshape(3, 4))
    (tmp_path / "metadata.tsv").write_text("cell_id\tsplit\n0\ttrain\n1\tval\n2\ttest\n")
    (tmp_path / "split_manifest.json").write_text(json.dumps({"encoder": {
        "vae_checkpoint": "/fixture/vae.pt", "vae_sha256": "a" * 64,
        "gene_vocab": "/fixture/vocab", "gene_vocab_sha256": "b" * 64,
        "n_vocab_genes": 4}}))
    return tmp_path


def capture(root):
    return capture_exported_inputs(
        representations=root / "representations.npz", metadata=root / "metadata.tsv",
        operation="training", objective="test population matching",
        resolved_config={"seed": 0, "split_seed": 42, "lr": 0.0003,
                         "lambda_w2": 1.0, "lambda_mmd": 1.0}, source_file=__file__)


def test_missing_encoder_stops_before_training_result_can_be_written(tmp_path):
    root = exported(tmp_path)
    (root / "split_manifest.json").write_text("{}")
    with pytest.raises(ProvenanceUnavailable, match="no encoder provenance"):
        capture(root)
    assert not (root / "results.json").exists()


def test_required_input_cannot_silently_disappear(tmp_path):
    root = exported(tmp_path)
    (root / "metadata.tsv").unlink()
    with pytest.raises(FileNotFoundError):
        capture(root)


def test_changed_input_refuses_to_replace_existing_results(tmp_path):
    root = exported(tmp_path)
    provenance = capture(root)
    output = root / "results.json"
    output.write_text('{"old": true}')
    (root / "metadata.tsv").write_text("a different split")
    with pytest.raises(ProvenanceUnavailable, match="input changed"):
        write_results(output, {"score": 1.0}, provenance)
    assert json.loads(output.read_text()) == {"old": True}
    assert not list(root.glob("*.partial"))


def test_writer_preserves_numerical_payload_and_records_actual_inputs(tmp_path):
    root = exported(tmp_path)
    provenance = capture(root)
    payload = {"score": 5.5109, "cfg": {"lr": 0.0003}, "history": [2.0, 1.0]}
    out = write_results(root / "results.json", payload, provenance)
    result = json.loads(out.read_text())
    for key, value in payload.items():
        assert result[key] == value
    assert result["provenance"]["schema_version"] == 2
    assert result["provenance"]["input_files"]["metadata"]["path"] == str(root / "metadata.tsv")
    assert result["provenance"]["encoder"]["vae_sha256"] == "a" * 64
    assert not list(root.glob("*.partial"))


def test_invalid_metrics_do_not_create_a_plausible_result(tmp_path):
    root = exported(tmp_path)
    with pytest.raises(ValueError):
        write_results(root / "results.json", {"score": float("nan")}, capture(root))
    assert not (root / "results.json").exists()


def test_native_space_is_explicit_and_has_no_fake_encoder(tmp_path):
    root = exported(tmp_path)
    (root / "split_manifest.json").write_text('{"representation_is_native_space": true}')
    p = capture(root)
    assert p.representation_kind == "native"
    assert p.encoder is None
    assert p.encoder_lineage_status == "not_applicable"


def test_legacy_manifest_and_retrospective_encoder_remain_distinct_unknowns(tmp_path):
    root = exported(tmp_path)
    assert capture(root).encoder_lineage_status == "unverified"
    path = root / "split_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["encoder_recorded_retrospectively"] = True
    path.write_text(json.dumps(manifest))
    assert capture(root).encoder_lineage_status == "operator_retrospective"


def test_old_v2_without_lineage_status_never_becomes_verified(tmp_path):
    from cellworldmodel.provenance.models import ArtifactProvenance
    record = capture(exported(tmp_path)).model_dump(mode="json")
    del record["encoder_lineage_status"]
    assert ArtifactProvenance.model_validate(record).encoder_lineage_status == "unverified"


def test_runtime_virtual_filename_is_not_mistaken_for_project_source(tmp_path, monkeypatch):
    import sys
    import types
    generated = types.ModuleType("_remote_module_non_scriptable")
    generated.__file__ = "<_remote_module_non_scriptable>.py"
    monkeypatch.setitem(sys.modules, generated.__name__, generated)
    record = capture(exported(tmp_path))
    assert record.code["runtime_virtual_module_filenames"][generated.__name__] == generated.__file__
    assert generated.__file__ not in record.code["loaded_project_python_sha256"]


def test_capture_does_not_advance_training_random_state(tmp_path):
    import torch
    root = exported(tmp_path)
    torch.manual_seed(3)
    np.random.seed(3)
    torch_state = torch.random.get_rng_state().clone()
    numpy_state = np.random.get_state()
    capture(root)
    assert torch.equal(torch_state, torch.random.get_rng_state())
    after = np.random.get_state()
    assert numpy_state[0] == after[0]
    assert np.array_equal(numpy_state[1], after[1])
    assert numpy_state[2:] == after[2:]


def test_retargeted_input_alias_is_detected(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.write_bytes(b"old")
    second.write_bytes(b"new")
    alias = tmp_path / "input-link"
    alias.symlink_to(first)
    captured = fingerprint_files({"checkpoint": alias})
    alias.unlink()
    alias.symlink_to(second)
    with pytest.raises(ProvenanceUnavailable, match="input changed"):
        verify_fingerprints(captured)


def test_checkpoint_changed_after_loading_cannot_be_rehashed_as_original(tmp_path):
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"loaded weights")
    captured = fingerprint_files({"checkpoint": checkpoint})
    checkpoint.write_bytes(b"replacement weights")
    with pytest.raises(ProvenanceUnavailable, match="input changed"):
        capture_inputs(operation="training", objective="population matching",
                       files={"checkpoint": checkpoint}, captured_files=captured,
                       resolved_config={"seed": 0}, source_file=__file__)


def test_changed_input_refuses_checkpoint_before_any_file_is_created(tmp_path):
    import torch
    from cellworldmodel.training.checkpointing import save_model_checkpoint
    root = exported(tmp_path)
    p = capture(root)
    (root / "metadata.tsv").write_text("changed")
    with pytest.raises(ProvenanceUnavailable, match="input changed"):
        save_model_checkpoint(root / "checkpoint.pt", torch.nn.Linear(2, 2),
                              provenance=p.model_dump(mode="json"))
    assert not (root / "checkpoint.pt").exists()


@pytest.mark.parametrize("ratios", [(-.1, .2, .9), (float("nan"), .2, .8),
                                  (float("inf"), 0., 0.)])
def test_split_schema_rejects_invalid_probabilities(ratios):
    from cellworldmodel.provenance.models import SplitProvenance
    with pytest.raises(ValueError):
        SplitProvenance(split_policy="per_timepoint", split_ratios=ratios, split_seed=42)


def test_representation_schema_rejects_nonhex_hash():
    from cellworldmodel.provenance.models import EncoderProvenance, RepresentationProvenance
    encoder = EncoderProvenance(vae_checkpoint="fixture", vae_sha256="a" * 64,
                               gene_vocab="fixture", gene_vocab_sha256="b" * 64, n_vocab_genes=4)
    with pytest.raises(ValueError):
        RepresentationProvenance(representation_dir="fixture", encoder=encoder,
                                 representations_sha256="x" * 64)


def test_perturbation_adapter_supported_without_changing_sampling(tmp_path):
    import pandas as pd
    from cellworldmodel.benchmark.branchsbm_adapter import PerturbationAdapter
    adapter = PerturbationAdapter.__new__(PerturbationAdapter)
    adapter.pc_cols = ["PC1", "PC2"]
    adapter.control_df = pd.DataFrame([[1., 2.], [3., 4.]], columns=adapter.pc_cols)
    adapter.perturbed_df = pd.DataFrame([[5., 6.], [7., 8.]], columns=adapter.pc_cols)
    adapter.train_src_idx = np.array([0])
    adapter.test_src_idx = np.array([1])
    p = capture_adapter_run(adapter=adapter, operation="training", objective="population matching",
                            resolved_config={"cfg": {}, "seed": 0}, source_file=__file__,
                            checkpoint_inputs={})
    assert p.representation_kind == "adapter_observed"
    pool = p.resolved_config["actual_training_pools"]["control_to_perturbed"]
    assert pool["target_indices"]["shape"] == [2]
    assert pool["source_indices"]["shape"] == [1]


def test_exported_splits_are_not_claimed_applied_by_legacy_runner(tmp_path):
    from cellworldmodel.benchmark.branchsbm_adapter import TimePointAdapter
    from cellworldmodel.training.split_policy import SplitIndices
    adapter = TimePointAdapter.__new__(TimePointAdapter)
    adapter.coords_by_t = {0.: np.ones((3, 2)), 1.: np.ones((4, 2))}
    adapter.timepoints = [0., 1.]
    adapter.train_src_idx = np.array([0, 1])
    adapter.test_src_idx = np.array([2])
    adapter.splits_by_t = {
        0.: SplitIndices(np.array([0]), np.array([1]), np.array([2])),
        1.: SplitIndices(np.array([0, 1]), np.array([2]), np.array([3]))}
    p = capture_adapter_run(adapter=adapter, operation="training", objective="population matching",
                            resolved_config={"cfg": {}, "seed": 0}, source_file=__file__,
                            checkpoint_inputs={})
    pool = p.resolved_config["actual_training_pools"]["0.0->1.0"]
    assert pool["target_indices"]["shape"] == [4]
    assert pool["policy"] == "legacy_source_only_split_all_targets"
    assert "exported_split_metadata_only" in p.resolved_config["actual_adapter_data"]["1.0"]


def test_norman_observed_conditions_preserve_actual_training_union(tmp_path):
    import pandas as pd
    from types import SimpleNamespace
    from cellworldmodel.benchmark.branchsbm_adapter import NormanAdapter
    adapter = NormanAdapter.__new__(NormanAdapter)
    adapter._X_pca = np.arange(12, dtype=np.float32).reshape(6, 2)
    adapter.condition_col = "condition"
    adapter.adata = SimpleNamespace(obs=pd.DataFrame({"condition": ["ctrl", "ctrl", "a", "b", "a+b", "a+b"]}))
    adapter.control_mask = np.array([True, True, False, False, False, False])
    adapter.train_conds = ["a", "b"]
    adapter.test_conds = ["a+b"]
    p = capture_adapter_run(adapter=adapter, operation="training", objective="population matching",
                            resolved_config={"cfg": {}, "seed": 0}, source_file=__file__,
                            checkpoint_inputs={})
    assert p.representation_kind == "adapter_observed"
    assert "unverified" in p.resolved_config["upstream_representation_lineage"]
    pool = p.resolved_config["actual_training_pools"]["condition_partition"]
    assert pool["target_indices"]["shape"] == [2]
    assert pool["drift_reference_indices"]["shape"] == [1]


def test_export_payload_replacement_cannot_borrow_a_stale_encoder_manifest(tmp_path):
    root = exported(tmp_path)
    manifest = json.loads((root / "split_manifest.json").read_text())
    manifest["produced_files"] = {
        name: fingerprint_file(root / name).model_dump(mode="json")
        for name in ("representations.npz", "metadata.tsv")}
    (root / "split_manifest.json").write_text(json.dumps(manifest))
    capture(root)
    np.savez(root / "representations.npz", scvi128=np.zeros((3, 4)))
    with pytest.raises(ProvenanceUnavailable, match="consumed artifact disagree"):
        capture(root)
