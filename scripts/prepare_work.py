#!/usr/bin/env python3
"""Prepare the work tree that the experiment modules read, from the released data and weights.

The dataset and model repositories publish the paper's files in a layout of their own: the weights as
``model.safetensors`` with ``config.json``, the cell states as ``processed/<study>/states.npz`` with ``cells.tsv``,
``standardization.npz`` and ``split_manifest.json``, the gene list as ``genes.tsv``, and the result files of the runs.
The experiment modules read the files that the runs wrote, in their formats and at their places under the work root:
torch checkpoints next to a ``results.json``, representation directories with ``representations.npz`` and
``metadata.tsv``, the parquet vocabulary of the encoder. This script writes those files from the released ones. (The
readings and checks under experiments/analyses read the published files directly.) It changes formats and names only:
every tensor, array and table is copied unchanged, and every checkpoint is rebuilt from the constructor its
``config.json`` names and loaded with ``strict=True`` before it is saved.

  python scripts/prepare_work.py                        # every group below except fate_run_commands and record_fresh
  python scripts/prepare_work.py --only encoder         # one group (repeat --only for several)
  python scripts/prepare_work.py --check                # verify the inputs and the prepared files; write nothing
  python scripts/prepare_work.py --list                 # print every file a group writes and what it is made from

Groups:
  encoder        weights/encoder/codec.pt and encoder/shared/codec/ckpt/s2xe.pt (byte-identical; the encoder
                 checkpoint in the format of the encoder modules and of the core package's codec),
                 weights/encoder/gene_vocab.parquet and foundation_corpus/catalog/gene_vocab.parquet (the vocabulary
                 file of the paper's runs, rebuilt byte for byte from genes.tsv with the pinned pyarrow)
  states         the representation directories of the eleven state sets (LARRY, Veres and ZESTA for forecasting, the
                 LARRY fate view, CellTag-multi, the six further time courses), and the cell tables of LARRY, Veres
                 and ZESTA as the reference metadata of the state builder
  fate_states    the per-cell fate pipeline's representation directory of every LARRY cell (fate/W/reps/weinrebs2xe/,
                 the space whose rows the fate view keeps; read by every LARRY export, table and scorer), and the
                 build records (build.json) of it, of the fate view and of CellTag-multi: the SHA-256 of the
                 directory's representations.npz and metadata.tsv, the two fields the fate modules read
  fate_ablation_states  the same for the two ablation chains: the fate view without day 4 (fate/W/reps/weinrebs2xex26/)
                 and the count-VAE encoder's LARRY space and fate view (fate/W/reps/weinrebs1xe/, weinrebs1xex/); and
                 the Gaussian-reconstruction encoder's LARRY space (fate/W/reps/weinrebs0rxe/), which the encoder
                 probes read (experiments.fate.pipeline enc-probe --arm s0rxe)
  earlier_encoder_states  the LARRY states under the earlier encoder of the clone-fate modules
                 (earlier_runs/matched_preprocessing_v1/representations/weinreb/: representations.npz and
                 metric_standardization.npz), the coordinates of their contexts and classifiers; the encoder's
                 target-pack step reads them too
  fate_inputs    files that the per-cell fate modules read and that no stage of this repository writes from the
                 released files (the stages that wrote them read files of earlier runs): the cell-cycle score of the
                 LARRY cells (self_coupling_core/s2xa/out/cycle.npz, cycle.json), the training-pool masks and their
                 record (fate/out/pool-masks.npz, view.json), the fate classifier check (fate/out/gt-clf.json), the
                 default WOT of CellTag-multi (fate/C/out/wot-C.npz, wot-C.json) and the lambda selection records of
                 the LARRY and CellTag-multi main chains (fate/W/out/lam-choice-main.json, fate/C/out/
                 lam-choice-main.json), whose round-0 S_pop and gate the round-0 gates of the self-coupling rounds
                 compare with
  dynamics       the pretrained dynamics model (forecasting/pretrain/.../model.pt), its completion record and its
                 registration as the start of the fate pipeline's pretrained-start chain (fate/W/pt/PT/init.json)
  per_cell_fate  the 18 per-cell fate generators (rounds 0-2, seeds 0-2, LARRY and CellTag-multi):
                 checkpoint_best_val.pt and results.json in the run directories that the self-coupling and export
                 modules read
  fate_commands  command.txt of the reference runs of earlier studies (experiments/fate/reference_commands.py): the
                 three energy-objective runs, from which every fate training command starts, and the self-coupling
                 core's runs in the adapted LARRY spaces (s2xa, s2xa26, s1xa), which the fate pipeline's commands
                 repeat and are checked against
  toy            the toy study's settings of the reported runs: the 4,000-update cap of the model
                 (toy_double_well/rt/CHREODE_MAX_UPDATES; without it the code trains 20,000 updates) and the copy of
                 the data build record (toy_double_well/record/data-build.json)
  pool_view      the forecasting pipeline's pool view, the representation root of its stages after pool
                 (forecasting/space/tier1ws/reps/n2nxe128/): LARRY's derived view in weinreb/, Veres and ZESTA as links
                 to their full representation directories (group states), as the pool stage makes them, and
                 pool-view.json
  evaluation_sets  the clone-fate evaluation sets: fate/clone_fate_metrics/evalset.npz (939 test sources) and, in
                 fate/clone_fate_calibration/, evalset-val.npz (validation sources) and evalset.npz (test sources by
                 clone unit), with evalset.json, the calibration module's record of the last two (their paths under the
                 work root and their SHA-256)
  technical_duplicates  the outputs of the LARRY technical-duplicate detection that the code reads
                 (states/technical_duplicates/out/: the seven files of its stages convert, pairs and expr)
  adaptation_records  the s2xa adaptation records whose fit rows the shared encoder's corpus step checks
                 (encoder/expanded_corpus/encv2/ckpt/s2xa-adapt-W-seed{0,1,2}.json,
                 self_coupling_core/s2xaC/encv2/ckpt/s2xa-adapt-C-seed0.json)
  time_course_records  build.json and audit/<data set>.json of the six further time courses (the build stages skip
                 a data set whose build.json exists; the plan stage reads both)
  second_lineage_states  the states of the second lineage system CellTag-multi in the representation directory of
                 experiments/fate/second_lineage_systems.py (fate/second_lineage_systems/representations/celltagiep/)
  orthologs      the one-to-one mouse-human ortholog table (foundation_corpus/orthologs/mouse_human_1to1.parquet)
  fate_run_commands  (on request) command.txt of the fate pipeline's runs whose commands the self-coupling modules
                 repeat with their own --lambda-psrc, --psrc-targets and --output-dir and check theirs against (the
                 lambda-3 chain, the CellTag-multi chain's rounds 1 and 2, round 1 of the chains without day 4 and
                 with the count-VAE encoder, rounds 1 and 2 of the pretrained-start chain). The fate pipeline does not
                 train the rounds of the last three: their commands come only from this group. The lambda-3 chain and
                 the CellTag-multi chain write theirs when the fate pipeline trains them, and their jobs refuse a run
                 directory that exists, so on such a work root do not run this group before training them; after a
                 run it only confirms that the files are the same
  record_fresh   (on request) the fate pipeline's record from a fresh run of experiments/fate/pipeline.py, in the
                 layout the fate-split readings read (records/fate_pipeline: its exports, with the figure exports, in
                 exports/, its score files in out/); experiments/analyses/fate_splits.py reads it with
                 CFMAIN_RS_REC=<work>/records/fate_pipeline

Inputs are read from paths.data() and paths.weights() (CW_DATA, CW_WEIGHTS) and checked against the SHA-256 of each
repository's MANIFEST.sha256, or of the release manifest given with --manifest, before they are used.  Outputs go under
paths.work() (CW_WORK).  A file that already exists is kept when it has the content this script would write; a file
with other content is never overwritten (the script stops and names it).  <work>/prepare-manifest.json lists every
prepared file with its group, its sources, its conversion, its SHA-256 and, for checkpoints, the content digest of the
state dict.  Run with numpy, pandas, pyarrow, torch and safetensors (environment/requirements-*.txt); the checkout's
src/ and root are put on the import path.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import io
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from experiments.analyses.fate_splits_common import FATE_PIPELINE_RECORD  # noqa: E402
from experiments.common import paths, weights  # noqa: E402

CHUNK = 1 << 22
MANIFEST_NAME = 'prepare-manifest.json'
GROUPS = ('encoder', 'states', 'fate_states', 'fate_ablation_states', 'earlier_encoder_states', 'fate_inputs',
          'dynamics', 'per_cell_fate', 'fate_commands', 'toy', 'pool_view', 'evaluation_sets', 'technical_duplicates',
          'adaptation_records', 'time_course_records', 'second_lineage_states', 'orthologs', 'fate_run_commands',
          'record_fresh')
DEFAULT_GROUPS = tuple(g for g in GROUPS if g not in ('fate_run_commands', 'record_fresh'))

# ------------------------------------------------------------------------------------------------ what goes where

# The encoder: its checkpoint is read as work/weights/encoder/codec.pt by the steps that build the core package's codec
# (experiments.common.weights) and as the shared-encoder step's output encoder/shared/codec/ckpt/s2xe.pt by the
# forecasting, fate and encoder modules; both files are written with the same bytes.
ENCODER_CHECKPOINTS = ('weights/encoder/codec.pt', 'encoder/shared/codec/ckpt/s2xe.pt')
ENCODER_VOCABULARIES = ('weights/encoder/gene_vocab.parquet', 'foundation_corpus/catalog/gene_vocab.parquet')
# fields of the encoder checkpoint that config.json does not hold under these names: the label of the count-splitting
# encoder in the experiment modules (latents are written under it) and its objective kind in the core package's codec
ENCODER_ARM, ENCODER_KIND = 's2xe', 'split'
# the pandas version recorded in the metadata of the vocabulary file of the paper's runs (written with pandas 3.0.1 and
# pyarrow 23.0.1); with the pinned pyarrow the rebuilt file has the original's bytes
VOCABULARY_PANDAS_VERSION = '3.0.1'

# state sets: directory in the dataset repository -> representation directory under the work root
STATES = (
    ('processed/larry', 'forecasting/space/full/reps/n2nxe128/weinreb'),
    ('processed/veres', 'forecasting/space/full/reps/n2nxe128/veres'),
    ('processed/zesta', 'forecasting/space/full/reps/n2nxe128/zestaspatial'),
    ('processed/larry/fate_view', 'fate/W/reps/weinrebs2xex'),
    ('processed/celltag_multi', 'fate/C/reps/celltags2xe'),
    ('processed/watermelon', 'further_time_courses/space/tier1ws/reps/n2nxe128/watermelon'),
    ('processed/notch1_wild_type', 'further_time_courses/space/tier1ws/reps/n2nxe128/notch1wt'),
    ('processed/notch1_knockout', 'further_time_courses/space/tier1ws/reps/n2nxe128/notch1ko'),
    ('processed/emt', 'further_time_courses/space/tier1ws/reps/n2nxe128/emt'),
    ('processed/renge', 'further_time_courses/space/tier1ws/reps/n2nxe128/renge'),
    ('processed/mosta', 'further_time_courses/space/tier1ws/reps/n2nxe128/mosta'),
)
STATE_FILES = (('states.npz', 'representations.npz'), ('cells.tsv', 'metadata.tsv'),
               ('standardization.npz', 'metric_standardization.npz'), ('split_manifest.json', 'split_manifest.json'))
STATE_EXTRA = {'processed/larry/fate_view': (('kept_rows.npy', 'kept_rows.npy'),)}
# the cell tables of LARRY, Veres and ZESTA are also the metadata of the earlier matched-preprocessing exports, which
# the state builder (experiments/states/encode_studies.py) and the forecasting pool step read as the reference row order
MATCHED_METADATA = (('processed/larry/cells.tsv', 'weinreb'), ('processed/veres/cells.tsv', 'veres'),
                    ('processed/zesta/cells.tsv', 'zestaspatial'))
MATCHED_ROOT = 'earlier_runs/matched_preprocessing_v1/representations'
# the LARRY states under the earlier encoder of the clone-fate modules (experiments/fate/clone_fate_metrics.py REP: keys
# scvi128, scvi128_z, pca and pca_z, checked by SHA-256; the standardization is checked against the scvi128 statistics)
EARLIER_ENCODER = (('processed/larry/earlier_encoder/states.npz', f'{MATCHED_ROOT}/weinreb/representations.npz'),
                   ('processed/larry/earlier_encoder/standardization.npz',
                    f'{MATCHED_ROOT}/weinreb/metric_standardization.npz'))

# the per-cell fate pipeline's representation directories that group states does not fill (experiments/fate/pipeline.py
# space_cfgs): directory -> {file of the directory: published file}. The full LARRY space is the encoding whose rows the
# fate view keeps (processed/larry/states.npz is another encoding of the same cells, apart by at most 2.4e-6)
FATE_STATES = {
    'fate_states': {
        'fate/W/reps/weinrebs2xe': {'representations.npz': 'processed/larry/fate_all_cells/states.npz',
                                    'metadata.tsv': 'processed/larry/cells.tsv',
                                    'metric_standardization.npz': 'processed/larry/fate_all_cells/standardization.npz',
                                    'split_manifest.json': 'processed/larry/fate_all_cells/split_manifest.json'}},
    'fate_ablation_states': {
        'fate/W/reps/weinrebs2xex26': {
            'representations.npz': 'processed/larry/fate_view_without_day_4/states.npz',
            'metadata.tsv': 'results/forecasting/held_out_time_points/folds/larry/time_4/view/metadata.tsv',
            'metric_standardization.npz': 'processed/larry/fate_view_without_day_4/standardization.npz',
            'split_manifest.json': 'processed/larry/fate_view_without_day_4/split_manifest.json',
            'kept_rows.npy': 'processed/larry/fate_view_without_day_4/kept_rows.npy'},
        'fate/W/reps/weinrebs1xe': {
            'representations.npz': 'processed/larry/count_vae_all_cells/states.npz',
            'metadata.tsv': 'processed/larry/cells.tsv',
            'metric_standardization.npz': 'processed/larry/count_vae_all_cells/standardization.npz',
            'split_manifest.json': 'processed/larry/count_vae_all_cells/split_manifest.json'},
        'fate/W/reps/weinrebs1xex': {
            'representations.npz': 'processed/larry/count_vae_fate_view/states.npz',
            'metadata.tsv': 'processed/larry/fate_view/cells.tsv',
            'metric_standardization.npz': 'processed/larry/count_vae_fate_view/standardization.npz',
            'split_manifest.json': 'processed/larry/count_vae_fate_view/split_manifest.json',
            'kept_rows.npy': 'processed/larry/fate_view/kept_rows.npy'}},
}
# the representation directories that get a build record (build.json), by group: the fate modules read its
# representations_sha256 and metadata_sha256 (space_cfgs, rep_array, write_table), and the CellTag-multi readiness check
# needs the file
# the Gaussian-reconstruction encoder's LARRY coordinates (encoder probes of Extended Data Fig. 1c): the released states
# hold them under key z; the fate pipeline reads key scvi128 of representations.npz in fate/W/reps/weinrebs0rxe/
S0RXE = ('results/encoder_comparison/states/input_reconstruction/larry.npz', 'fate/W/reps/weinrebs0rxe',
         'processed/larry/cells.tsv')
FATE_BUILD_RECORDS = {
    'fate_states': ('fate/W/reps/weinrebs2xe', 'fate/W/reps/weinrebs2xex', 'fate/C/reps/celltags2xe'),
    'fate_ablation_states': ('fate/W/reps/weinrebs2xex26', 'fate/W/reps/weinrebs1xe', 'fate/W/reps/weinrebs1xex'),
}

# files that the per-cell fate modules read and that no stage of this repository writes from the released files:
# published file -> work path. The JSON files are cleaned copies that keep every field the code reads (sha256 of the
# cycle score, pool_masks_sha256, pass, and npz_sha256, the draws' draw_sha256 and GT_wot_C of the CellTag-multi WOT,
# the round-0 S_pop and gate of the lambda selection records)
FATE_INPUTS = (('results/per_cell_fate/larry/cycle_regression/cycle.npz', 'self_coupling_core/s2xa/out/cycle.npz'),
               ('results/per_cell_fate/larry/cycle_regression/cycle.json', 'self_coupling_core/s2xa/out/cycle.json'),
               ('splits/larry/fate_pool/pool_masks.npz', 'fate/out/pool-masks.npz'),
               ('splits/larry/fate_pool/view.json', 'fate/out/view.json'),
               ('splits/larry/fate_pool/gate_classifier.json', 'fate/out/gt-clf.json'),
               ('results/per_cell_fate/celltag_multi/references/wot_default/wot.npz', 'fate/C/out/wot-C.npz'),
               ('results/per_cell_fate/celltag_multi/references/wot_default/wot.json', 'fate/C/out/wot-C.json'),
               # the main chains' lambda selection records (experiments/self_coupling/rounds_larry.py and
               # rounds_celltag_multi.py, MAIN_LAM_CHOICE); not at the path their own lam stages write
               ('results/per_cell_fate/larry/selection/lambda_choice.json', 'fate/W/out/lam-choice-main.json'),
               ('results/per_cell_fate/celltag_multi/selection/lambda_choice.json', 'fate/C/out/lam-choice-main.json'))

# the pretrained dynamics model, and its registration as the start of the pretrained-start chain of the fate pipeline
# (experiments/fate/pipeline.py: stage pt-register writes it, pt_record reads 'checkpoint' and 'sha256')
DYNAMICS_DIR = 'forecasting/pretrain/PT-SL-s2xe+'
PT_START = 'fate/W/pt/PT/init.json'

# per-cell fate generators: (study, round) -> run directory under the work root ({seed} = 0, 1, 2)
GENERATOR_RUNS = {
    ('larry', 0): 'fate/W/runs/L-e/seed{seed}',
    ('larry', 1): 'self_coupling_rounds/W/L1/runs/D1-r1/seed{seed}',
    ('larry', 2): 'self_coupling_rounds/W/L1/runs/D1-r2/seed{seed}',
    ('celltag_multi', 0): 'fate/C/runs/L-e-C/seed{seed}',
    ('celltag_multi', 1): 'self_coupling_rounds/celltag/C/L3/runs/D1-C/seed{seed}',
    ('celltag_multi', 2): 'self_coupling_rounds/celltag/C/L3/r2/runs/D1-C/seed{seed}',
}
GENERATOR_DATASET = {'larry': 'paper_native_weinrebs2xex', 'celltag_multi': 'paper_native_celltags2xe'}
SEEDS = (0, 1, 2)

# the toy study: the update cap of the reported runs (experiments/toy/train_models.py reads rt/CHREODE_MAX_UPDATES) and
# the data build record that experiments/toy/test_start_fates.py checks the toy data against
TOY_CAP = ('toy_double_well/rt/CHREODE_MAX_UPDATES', b'4000\n')
TOY_RECORD = ('readings/fig3/toy_double_well/data_build.json', 'toy_double_well/record/data-build.json')

# the forecasting pipeline's pool view (pool_root() of experiments/forecasting/pipeline.py, written by its pool stage):
# published file -> file under the pool root; Veres and ZESTA are links to their full representation directories
POOL_ROOT = 'forecasting/space/tier1ws/reps/n2nxe128'
POOL_VIEW = (('processed/forecasting_view/larry/states.npz', 'weinreb/representations.npz'),
             ('processed/larry/fate_view/cells.tsv', 'weinreb/metadata.tsv'),
             ('processed/forecasting_view/larry/standardization.npz', 'weinreb/metric_standardization.npz'),
             ('processed/forecasting_view/larry/parent_row_ids.npz', 'weinreb/parent_row_ids.npz'),
             ('processed/forecasting_view/larry/split_manifest.json', 'weinreb/split_manifest.json'),
             ('processed/forecasting_view/pool_view.json', 'pool-view.json'))
POOL_LINKS = (('veres', '../../../full/reps/n2nxe128/veres'),
              ('zestaspatial', '../../../full/reps/n2nxe128/zestaspatial'))

# the clone-fate evaluation sets (experiments/fate/clone_fate_metrics.py, clone_fate_calibration.py)
EVALUATION_SETS = (('splits/larry/fate_evaluation_set.npz', 'fate/clone_fate_metrics/evalset.npz'),
                   ('splits/larry/fate_evaluation_set_validation.npz', 'fate/clone_fate_calibration/evalset-val.npz'),
                   ('splits/larry/fate_evaluation_set_units.npz', 'fate/clone_fate_calibration/evalset.npz'))
# the record that clone_fate_calibration.load_evalsets checks its sets against: (record, {name: published file}, the
# published first-round set, whose digest it also checks)
EVALUATION_RECORD = ('fate/clone_fate_calibration/evalset.json',
                     {'test': 'splits/larry/fate_evaluation_set_units.npz',
                      'val': 'splits/larry/fate_evaluation_set_validation.npz'},
                     'splits/larry/fate_evaluation_set.npz')

# the technical-duplicate detection's outputs that the code reads (experiments/states/technical_duplicates.py, OUT):
# the files of its stages convert, pairs and expr, published under the names the code wrote
TECHNICAL_DUPLICATES = ('splits/larry/technical_duplicate_detection', 'states/technical_duplicates/out',
                        ('convert.json', 'counts.npz', 'counts-cells.npz', 'pairs.json', 'pairs.npz', 'expr.json',
                         'expr-pairs.npz'))

# the s2xa adaptation records (experiments/encoder/train_shared_encoder.py, S2XA_W_REC and S2XA_C_REC)
ADAPTATION_RECORDS = tuple(
    [(f'results/encoder_comparison/adapted_space/adaptation_larry_seed_{s}.json',
      f'encoder/expanded_corpus/encv2/ckpt/s2xa-adapt-W-seed{s}.json') for s in (0, 1, 2)]
    + [('results/encoder_comparison/adapted_space/adaptation_celltag_multi_seed_0.json',
        'self_coupling_core/s2xaC/encv2/ckpt/s2xa-adapt-C-seed0.json')])

# the build and audit records of the further time courses (experiments/forecasting/further_time_courses.py): each
# state set of STATES under further_time_courses/ gets its build.json, and audit/<data set>.json
TIME_COURSE_ROOT = 'further_time_courses/'
TIME_COURSE_AUDIT = 'further_time_courses/audit'

# the second lineage system's states (an earlier encoder's: keys scvi128, scvi128_z, pca, pca_z), for
# experiments/fate/second_lineage_systems.py (REP_ROOT/<data set>): published folder -> representation directory, and
# the cell table that is its metadata.tsv (the published processed/celltag_multi/cells.tsv)
SECOND_LINEAGE = (('processed/second_lineage_systems/celltag_multi',
                   'fate/second_lineage_systems/representations/celltagiep', 'processed/celltag_multi/cells.tsv'),)

# the ortholog table, at the path that configs/dynamics_pretraining.yaml names as gene_vocab.source
ORTHOLOGS = ('vocab/mouse_human_1to1.parquet', 'foundation_corpus/orthologs/mouse_human_1to1.parquet')

# the fate pipeline's record (FATE_PIPELINE_RECORD of experiments/analyses/fate_splits_common.py, under the work root),
# in the record layout the fate-split readings read, from a fresh run (group record_fresh): fresh outputs of
# experiments/fate/pipeline.py -> record folder
RECORD_DIR = FATE_PIPELINE_RECORD.relative_to(paths.work()).as_posix()
FRESH_SOURCES = (('fate/record-exports', 'exports'), ('fate/record/exports', 'exports'), ('fate/score', 'out'))


# ------------------------------------------------------------------------------------------------ files


def log(msg):
    print(f'[prepare {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(CHUNK), b''):
            h.update(block)
    return h.hexdigest()


class Inputs:
    """The files of the two downloaded repositories (key 'data': paths.data(), key 'weights': paths.weights()), each
    checked against its repository's manifest before it is used."""

    def __init__(self, release_manifest: Path | None):
        self.roots = {'data': paths.data(), 'weights': paths.weights()}
        self.release = json.loads(release_manifest.read_text()) if release_manifest else None
        self.expected: dict[str, dict[str, str] | None] = {}
        self.checked: dict[tuple[str, str], str] = {}

    def manifest(self, key: str) -> dict[str, str]:
        if key not in self.expected:
            tree = self.roots[key] / 'MANIFEST.sha256'
            if self.release is not None:
                digests = {p: f['sha256'] for p, f in self.release['files'].items() if f['repository'] == key}
            elif tree.is_file():
                digests = {}
                for line in tree.read_text().splitlines():
                    if line.strip():
                        digest, rel = line.split(None, 1)
                        digests[rel.strip()] = digest
            else:
                raise SystemExit(f'no manifest for the {key} repository: {tree} is missing and no --manifest was given')
            self.expected[key] = digests
        return self.expected[key]

    def path(self, key: str, rel: str) -> Path:
        """The checked path of a repository file."""
        self.sha(key, rel)
        return self.roots[key] / rel

    def sha(self, key: str, rel: str) -> str:
        if (key, rel) not in self.checked:
            expected = self.manifest(key).get(rel)
            path = self.roots[key] / rel
            if expected is None:
                raise SystemExit(f'{key}:{rel} is not listed in the manifest of the {key} repository')
            if not path.is_file():
                raise SystemExit(f'{path} is missing (download it with scripts/download.py)')
            got = file_sha256(path)
            if got != expected:
                raise SystemExit(f'{path}: sha256 {got} differs from the manifest ({expected})')
            self.checked[(key, rel)] = got
        return self.checked[(key, rel)]


class Outputs:
    """Writes under the work root; an existing file is kept when its content equals what would be written and is
    never overwritten when it differs.  Every file is recorded for the preparation manifest."""

    def __init__(self, dry: bool):
        self.work = paths.work()
        self.dry = dry
        self.entries: dict[str, dict] = {}
        self.counts = {'written': 0, 'kept': 0}

    def _record(self, rel, group, sources, conversion, digest, size, **extra):
        self.entries[rel] = {'group': group, 'sources': sources, 'conversion': conversion, 'sha256': digest,
                             'bytes': size, **extra}

    def _existing(self, path: Path, digest: str) -> bool:
        if not path.exists() and not path.is_symlink():
            return False
        if path.is_dir():
            raise SystemExit(f'{path} is a directory; move it aside first')
        got = file_sha256(path)
        if got != digest:
            raise SystemExit(f'{path} exists with other content (sha256 {got}, this step writes {digest}); it is not '
                             f'overwritten: move it aside and run again')
        return True

    def put_bytes(self, rel, data: bytes, group, sources, conversion, **extra):
        path = self.work / rel
        digest = hashlib.sha256(data).hexdigest()
        if not self.dry:
            if self._existing(path, digest):
                self.counts['kept'] += 1
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name(path.name + '.prepare-tmp')
                tmp.write_bytes(data)
                os.replace(tmp, path)
                self.counts['written'] += 1
        self._record(rel, group, sources, conversion, digest, len(data), **extra)

    def put_link(self, rel, target: str, group, sources, conversion):
        """A relative symbolic link rel -> target (relative to rel's folder), as the code makes it; an existing link
        with the same target is kept, anything else at rel stops the step."""
        path = self.work / rel
        if not self.dry:
            if path.is_symlink():
                if os.readlink(path) != target:
                    raise SystemExit(f'{path} links to {os.readlink(path)}, this step links it to {target}; it is not '
                                     f'replaced: move it aside and run again')
                self.counts['kept'] += 1
            elif path.exists():
                raise SystemExit(f'{path} exists and is not a link; move it aside and run again')
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.symlink_to(target, target_is_directory=True)
                self.counts['written'] += 1
        self._record(rel, group, sources, conversion, None, None, link=target)

    def put_copy(self, rel, src: Path, src_sha: str | None, group, sources, conversion):
        """Byte copy of src, checked against src_sha while copying (None: a fresh output of the work tree, whose
        digest is taken as it is)."""
        path = self.work / rel
        if self.dry:
            self._record(rel, group, sources, conversion, src_sha, None)
            return
        size = src.stat().st_size
        expected = src_sha or file_sha256(src)
        if self._existing(path, expected):
            self.counts['kept'] += 1
            self._record(rel, group, sources, conversion, expected, size)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + '.prepare-tmp')
        h = hashlib.sha256()
        with open(src, 'rb') as fi, open(tmp, 'wb') as fo:
            for block in iter(lambda: fi.read(CHUNK), b''):
                h.update(block)
                fo.write(block)
        if h.hexdigest() != expected:
            tmp.unlink()
            raise SystemExit(f'{src} changed while it was copied (sha256 {h.hexdigest()}, expected {expected})')
        os.replace(tmp, path)
        self.counts['written'] += 1
        self._record(rel, group, sources, conversion, expected, size)


def torch_bytes(obj) -> bytes:
    """torch.save of obj into memory (the same objects give the same bytes with the same torch version)."""
    import torch
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


def read_config(inp: Inputs, rel: str) -> dict:
    return json.loads(inp.path('weights', rel).read_text())


def build_module(constructor: dict):
    """The module a released config.json's constructor names, built by its builder with its arguments."""
    module_name, _, function = constructor['builder'].rpartition('.')
    builder = getattr(importlib.import_module(module_name), function)
    if function == 'build_foundation_vae':
        model = builder(constructor['architecture'], n_genes=int(constructor['n_genes']),
                        latent_dim=int(constructor['latent_dim']), n_batches=int(constructor['n_batches']),
                        **constructor.get('overrides', {}))
    elif function == 'build_model':
        model = builder(constructor['method'], int(constructor['dim']), dict(constructor['cfg']),
                        float(constructor['tau_init']))
    else:
        raise SystemExit(f'unknown builder {constructor["builder"]}')
    named_module, _, named = constructor['class'].rpartition('.')
    named_obj = getattr(importlib.import_module(named_module), named)
    # config.json names the class, or the factory function that builds it in the class's module
    if not (type(model) is named_obj or (not isinstance(named_obj, type) and named_module == type(model).__module__)):
        raise SystemExit(f'{constructor["builder"]} built {type(model).__module__}.{type(model).__qualname__}, '
                         f'config.json names {constructor["class"]}')
    return model


def released_state_dict(inp: Inputs, weights_rel: str, constructor: dict):
    """The state dict of a released weight file, in the module's key order: the module is built from the constructor
    and loads the safetensors tensors with strict=True; its content digest must equal the published one."""
    from safetensors.torch import load_file
    tensors = load_file(str(inp.path('weights', weights_rel)), device='cpu')
    model = build_module(constructor)
    model.load_state_dict(tensors, strict=True)
    state = model.state_dict()
    digest = weights.state_dict_sha256(state)
    published = {path: content for path, content in weights.PUBLISHED.values()}
    if published.get(weights_rel) != digest:
        raise SystemExit(f'{weights_rel}: state-dict digest {digest} differs from the published '
                         f'{published.get(weights_rel)}')
    if weights.state_dict_sha256(tensors) != digest:
        raise SystemExit(f'{weights_rel}: the module changed tensors while loading them')
    return state, digest, int(sum(t.numel() for t in state.values()))


def research_digest(weights_rel: str) -> str:
    """The file digest of the original checkpoint whose weights a released file holds."""
    for original, (path, _) in weights.PUBLISHED.items():
        if path == weights_rel:
            return original
    raise SystemExit(f'{weights_rel} is not a published weight')


# ------------------------------------------------------------------------------------------------ groups


def group_encoder(inp: Inputs, out: Outputs):
    """The encoder checkpoint (two byte-identical copies) and the vocabulary file (two byte-identical copies)."""
    sources = ['weights:encoder/model.safetensors', 'weights:encoder/config.json']
    if out.dry:
        for rel in ENCODER_CHECKPOINTS:
            out._record(rel, 'encoder', sources,
                        'encoder checkpoint (state_dict and the fields of the encoder modules)', None, None)
        for rel in ENCODER_VOCABULARIES:
            out._record(rel, 'encoder', ['weights:encoder/genes.tsv'], 'parquet vocabulary', None, None)
        return
    cfg = read_config(inp, 'encoder/config.json')
    cons, training = cfg['constructor'], cfg['training']
    leaves = list(cfg['decoder_leaf_index'])
    if (cfg['kind'] != 'encoder' or cons['architecture'] != 'strict_scvi1024' or int(cons['n_batches']) != len(leaves)
            or not training['objective'].startswith('count splitting')):
        raise SystemExit('encoder/config.json does not describe the count-splitting encoder')
    state, digest, _ = released_state_dict(inp, 'encoder/model.safetensors', cons)
    checkpoint = {'state_dict': state, 'arm': ENCODER_ARM, 'kind': ENCODER_KIND, 'latent': int(cons['latent_dim']),
                  'beta': None, 'G': int(cons['n_genes']), 'n_batches': int(cons['n_batches']),
                  'leaf_code': {leaf: i for i, leaf in enumerate(leaves)}, 'adapt_target': None, 'init': None,
                  'steps': int(training['steps']), 'batch': int(training['cells_per_step']),
                  'seed': int(training['seed']),
                  'prepared_from': {'weights': 'encoder/model.safetensors', 'config': 'encoder/config.json',
                                    'original_sha256': research_digest('encoder/model.safetensors')}}
    data = torch_bytes(checkpoint)
    for rel in ENCODER_CHECKPOINTS:
        out.put_bytes(rel, data, 'encoder', sources,
                      'model rebuilt from constructor, safetensors loaded strict; dict with state_dict, arm, kind, '
                      'latent, G, n_batches, leaf_code, steps, batch, seed (the encoder modules\' checkpoint)',
                      state_dict_sha256=digest)
    del state, checkpoint, data
    from cellworldmodel.foundation.codec import SCVI128_GENE_VOCAB_SHA256
    vocab = vocabulary_parquet(inp.path('weights', 'encoder/genes.tsv'))
    identical = hashlib.sha256(vocab).hexdigest() == SCVI128_GENE_VOCAB_SHA256
    if not identical:
        log(f'warning: the vocabulary file differs from the one of the paper\'s runs ({SCVI128_GENE_VOCAB_SHA256}); '
            f'its content is the same, but the modules that check its file digest need the pinned pyarrow')
    for rel in ENCODER_VOCABULARIES:
        out.put_bytes(rel, vocab, 'encoder', ['weights:encoder/genes.tsv'],
                      'genes.tsv -> parquet (int64 and large_string columns, empty fields as nulls, the original '
                      'pandas metadata)', identical_to_original=identical)


def vocabulary_parquet(tsv: Path) -> bytes:
    """genes.tsv -> the parquet vocabulary of the paper's runs: canonical_index as int64, every other column as
    large_string with empty fields as nulls, the original file's pandas metadata, pyarrow's default writer settings;
    checked by writing it back to the TSV."""
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    raw = tsv.read_bytes()
    table = pd.read_csv(io.BytesIO(raw), sep='\t', dtype=str, keep_default_na=False, na_values=[''])
    if list(table.columns[:2]) != ['canonical_index', 'canonical_gene']:
        raise SystemExit(f'{tsv}: unexpected columns {list(table.columns)}')
    index = table['canonical_index'].astype('int64')
    if not np.array_equal(index.to_numpy(), np.arange(len(table))):
        raise SystemExit(f'{tsv}: canonical_index is not the row number')
    arrays, fields, columns = [], [], []
    for name in table.columns:
        if name == 'canonical_index':
            arrays.append(pa.array(index.to_numpy(), type=pa.int64()))
            fields.append(pa.field(name, pa.int64()))
            types = ('int64', 'int64')
        else:
            arrays.append(pa.array([None if pd.isna(v) else v for v in table[name].tolist()], type=pa.large_string()))
            fields.append(pa.field(name, pa.large_string()))
            types = ('object', 'str')
        columns.append({'name': name, 'field_name': name, 'pandas_type': types[0], 'numpy_type': types[1],
                        'metadata': None})
    meta = {'index_columns': [], 'column_indexes': [], 'columns': columns, 'attributes': {},
            'creator': {'library': 'pyarrow', 'version': pa.__version__}, 'pandas_version': VOCABULARY_PANDAS_VERSION}
    schema = pa.schema(fields, metadata={b'pandas': json.dumps(meta).encode()})
    sink = pa.BufferOutputStream()
    pq.write_table(pa.Table.from_arrays(arrays, schema=schema), sink)
    data = sink.getvalue().to_pybytes()
    back = pd.read_parquet(io.BytesIO(data))
    buf = io.StringIO()
    back.to_csv(buf, sep='\t', index=False, lineterminator='\n')
    if buf.getvalue().encode() != raw:
        raise SystemExit(f'{tsv}: the parquet vocabulary does not write back to the same TSV')
    return data


def copy_published(inp: Inputs, out: Outputs, src: str, dst: str, group: str, conversion: str = 'byte copy'):
    """A byte copy of the dataset repository's file src at the work path dst, checked against the manifest."""
    sha = None if out.dry else inp.sha('data', src)
    out.put_copy(dst, inp.roots['data'] / src, sha, group, [f'data:{src}'], conversion)


def group_states(inp: Inputs, out: Outputs):
    """Byte copies of the released state files under the names of the representation directories."""
    for src_dir, dst_dir in STATES:
        for src, dst in STATE_FILES + STATE_EXTRA.get(src_dir, ()):
            copy_published(inp, out, f'{src_dir}/{src}', f'{dst_dir}/{dst}', 'states',
                           'byte copy' + (' (the released manifest, with repository paths)'
                                          if src == 'split_manifest.json' else ''))
    for rel, name in MATCHED_METADATA:
        sha = None if out.dry else inp.sha('data', rel)
        out.put_copy(f'{MATCHED_ROOT}/{name}/metadata.tsv', inp.roots['data'] / rel, sha, 'states', [f'data:{rel}'],
                     'byte copy (the reference row order of the state builder)')


def state_sources(rep_dir: str) -> tuple[str, str]:
    """The published files that a prepared representation directory's representations.npz and metadata.tsv copy."""
    for directories in FATE_STATES.values():
        if rep_dir in directories:
            return directories[rep_dir]['representations.npz'], directories[rep_dir]['metadata.tsv']
    for src_dir, dst_dir in STATES:
        if dst_dir == rep_dir:
            return f'{src_dir}/states.npz', f'{src_dir}/cells.tsv'
    raise SystemExit(f'{rep_dir}: no published states')


def build_record(inp: Inputs, out: Outputs, rep_dir: str, group: str):
    """build.json of a representation directory: the SHA-256 of its representations.npz and metadata.tsv, which are
    byte copies of published files, so these are the digests of those files (and of the files of the paper's runs)."""
    states, cells = state_sources(rep_dir)
    sources = [f'data:{states}', f'data:{cells}']
    if out.dry:
        out._record(f'{rep_dir}/build.json', group, sources, 'build record', None, None)
        return
    record = {'representations_sha256': inp.sha('data', states), 'metadata_sha256': inp.sha('data', cells),
              'prepared_from': {'representations': states, 'metadata': cells}}
    out.put_bytes(f'{rep_dir}/build.json', (json.dumps(record, indent=1) + '\n').encode(), group, sources,
                  'build record: representations_sha256 and metadata_sha256 (the digests of the directory\'s '
                  'representations.npz and metadata.tsv)')


def fate_directories(inp: Inputs, out: Outputs, group: str):
    """Byte copies of the published files of the group's representation directories, and the build records."""
    for rep_dir, files in FATE_STATES[group].items():
        for dst, src in files.items():
            copy_published(inp, out, src, f'{rep_dir}/{dst}', group,
                           'byte copy' + (' (the released manifest, with repository paths)'
                                          if dst == 'split_manifest.json' else ''))
    for rep_dir in FATE_BUILD_RECORDS[group]:
        build_record(inp, out, rep_dir, group)


def group_fate_states(inp: Inputs, out: Outputs):
    """The fate pipeline's full LARRY space and the build records of it, of the fate view and of CellTag-multi."""
    fate_directories(inp, out, 'fate_states')


def group_fate_ablation_states(inp: Inputs, out: Outputs):
    """The representation directories of the ablation chains without day 4 and with the count-VAE encoder, and the
    Gaussian-reconstruction encoder's LARRY space for the encoder probes."""
    fate_directories(inp, out, 'fate_ablation_states')
    src, rep_dir, cells = S0RXE
    group = 'fate_ablation_states'
    conversion = "the array z of the released states saved under key scvi128 with numpy.savez (values unchanged)"
    copy_published(inp, out, cells, f'{rep_dir}/metadata.tsv', group)
    if out.dry:
        out._record(f'{rep_dir}/representations.npz', group, [f'data:{src}'], conversion, None, None)
        out._record(f'{rep_dir}/build.json', group, [f'data:{src}', f'data:{cells}'], 'build record', None, None)
        return
    import numpy as np
    with np.load(inp.path('data', src)) as z:
        array = z['z']
    buf = io.BytesIO()
    np.savez(buf, scvi128=array)
    data = buf.getvalue()
    out.put_bytes(f'{rep_dir}/representations.npz', data, group, [f'data:{src}'], conversion)
    record = {'representations_sha256': hashlib.sha256(data).hexdigest(), 'metadata_sha256': inp.sha('data', cells),
              'prepared_from': {'representations': f'{src} (key z, saved under key scvi128)', 'metadata': cells}}
    out.put_bytes(f'{rep_dir}/build.json', (json.dumps(record, indent=1) + '\n').encode(), group,
                  [f'data:{src}', f'data:{cells}'], 'build record: representations_sha256 and metadata_sha256 (the '
                  'digests of the directory\'s representations.npz and metadata.tsv)')


def group_earlier_encoder_states(inp: Inputs, out: Outputs):
    """Byte copies of the LARRY states and standardization under the earlier encoder of the clone-fate modules."""
    for src, dst in EARLIER_ENCODER:
        copy_published(inp, out, src, dst, 'earlier_encoder_states')


def group_fate_inputs(inp: Inputs, out: Outputs):
    """Byte copies of the cell-cycle score, the training-pool masks, the classifier check, the CellTag-multi WOT and the
    main chains' lambda selection records under the names the fate modules read."""
    for src, dst in FATE_INPUTS:
        copy_published(inp, out, src, dst, 'fate_inputs',
                       'byte copy' + (' (the released record)' if src.endswith('.json') else ''))


def group_dynamics(inp: Inputs, out: Outputs):
    """The pretrained dynamics model in the format the fine-tuning reads (model_state_dict, with its config) and the
    completion record the forecasting modules check it against."""
    sources = ['weights:dynamics/pretrained/model.safetensors', 'weights:dynamics/pretrained/config.json']
    model_rel = f'{DYNAMICS_DIR}/dyn_steps28400/model.pt'
    if out.dry:
        out._record(model_rel, 'dynamics', sources, 'checkpoint with model_state_dict', None, None)
        out._record(f'{DYNAMICS_DIR}/completion.json', 'dynamics', [model_rel], 'completion record', None, None)
        out._record(PT_START, 'dynamics', [model_rel], 'registration of the pretrained start', None, None)
        return
    cfg = read_config(inp, 'dynamics/pretrained/config.json')
    cons = cfg['constructor']
    if int(cfg['training']['steps']) != 28400:
        raise SystemExit('dynamics/pretrained/config.json: not the 28,400-update pretraining')
    state, digest, n_params = released_state_dict(inp, 'dynamics/pretrained/model.safetensors', cons)
    checkpoint = {'model_state_dict': state,
                  'config': {'objective': cfg['training']['objective'], 'method': cons['method'],
                             'train_cfg': dict(cons['cfg']), 'latent_dim': int(cons['dim']),
                             'step': int(cfg['training']['steps'])},
                  'prepared_from': {'weights': 'dynamics/pretrained/model.safetensors',
                                    'config': 'dynamics/pretrained/config.json',
                                    'original_sha256': research_digest('dynamics/pretrained/model.safetensors')}}
    data = torch_bytes(checkpoint)
    out.put_bytes(model_rel, data, 'dynamics', sources,
                  'model rebuilt from constructor, safetensors loaded strict; dict with model_state_dict and config '
                  '(train_cfg = the constructor\'s cfg)', state_dict_sha256=digest)
    completion = {'model_sha256': hashlib.sha256(data).hexdigest(), 'state_dict_sha256': digest, 'n_params': n_params,
                  'prepared_from': checkpoint['prepared_from']}
    out.put_bytes(f'{DYNAMICS_DIR}/completion.json', (json.dumps(completion, indent=1) + '\n').encode(), 'dynamics',
                  [model_rel], 'completion record of the prepared model (model_sha256 = its file digest)')
    start = {'prefix': 'PT', 'checkpoint': str(paths.work(model_rel).resolve()), 'sha256': completion['model_sha256'],
             'note': 'the released pretrained dynamics model (dynamics/pretrained), prepared by '
                     'scripts/prepare_work.py'}
    out.put_bytes(PT_START, (json.dumps(start, indent=1) + '\n').encode(), 'dynamics', [model_rel],
                  'registration of the pretrained start (the fields pt-register writes; checkpoint = absolute path)')


def group_per_cell_fate(inp: Inputs, out: Outputs):
    """The 18 generators: checkpoint_best_val.pt (model_state_dict and the run's settings) and results.json (the
    fields the loaders read: method, cfg, tau_init; and the run's settings) in each run directory."""
    for (study, round_), pattern in GENERATOR_RUNS.items():
        for seed in SEEDS:
            base = f'per_cell_fate/{study}/round_{round_}/seed_{seed}'
            run = pattern.format(seed=seed)
            sources = [f'weights:{base}/model.safetensors', f'weights:{base}/config.json']
            if out.dry:
                out._record(f'{run}/checkpoint_best_val.pt', 'per_cell_fate', sources, 'checkpoint', None, None)
                out._record(f'{run}/results.json', 'per_cell_fate', [f'weights:{base}/config.json'], 'run record',
                            None, None)
                continue
            cfg = read_config(inp, f'{base}/config.json')
            if (cfg['study'], int(cfg['round']), int(cfg['seed'])) != (study, round_, seed):
                raise SystemExit(f'{base}/config.json describes another run')
            cons = cfg['constructor']
            if set(cons['cfg']) & set(cfg['training_cfg']):
                raise SystemExit(f'{base}/config.json: the constructor and training settings share keys')
            state, digest, n_params = released_state_dict(inp, f'{base}/model.safetensors', cons)
            run_cfg = dict(sorted({**cons['cfg'], **cfg['training_cfg']}.items()))
            best = {'event': 'best_validation', **cfg['best_validation']}
            settings = {'method': cons['method'], 'dataset': GENERATOR_DATASET[study], 'cfg': run_cfg,
                        'epochs': int(cfg['epochs']), 'pcs': int(cfg['pcs']), 'n_params': n_params,
                        'split_seed': int(cfg['split_seed']), 'model_seed': int(cfg['model_seed']),
                        'tau_init': float(cfg['tau_init']), 'init_checkpoint': None, 'init_info': None,
                        'model_config_checkpoint': None, 'model_config_updates': {}}
            prepared = {'weights': f'{base}/model.safetensors', 'config': f'{base}/config.json',
                        'original_sha256': research_digest(f'{base}/model.safetensors')}
            checkpoint = {**settings, 'best_validation': best, 'model_state_dict': state, 'schema_version': 1,
                          'prepared_from': prepared}
            out.put_bytes(f'{run}/checkpoint_best_val.pt', torch_bytes(checkpoint), 'per_cell_fate', sources,
                          'model rebuilt from constructor, safetensors loaded strict; dict with model_state_dict, '
                          'method, cfg (constructor cfg + training_cfg), tau_init and the run settings',
                          state_dict_sha256=digest)
            results = {'best_validation': best, 'cfg': run_cfg, 'dataset': settings['dataset'],
                       'epochs': settings['epochs'], 'init_checkpoint': None, 'init_info': None,
                       'method': settings['method'], 'model_config_checkpoint': None, 'model_config_updates': {},
                       'n_params': n_params, 'pcs': settings['pcs'], 'seed': settings['model_seed'],
                       'split_seed': settings['split_seed'], 'tau_init': settings['tau_init'],
                       'prepared_from': prepared}
            out.put_bytes(f'{run}/results.json', (json.dumps(results, indent=1) + '\n').encode(), 'per_cell_fate',
                          [f'weights:{base}/config.json'], 'run record: method, cfg, tau_init and the run settings')
            del state, checkpoint
            log(f'{run}: done')


def reference_commands(out: Outputs, group: str, sets):
    """command.txt of every reference run of the sets, from the explicit commands of
    experiments/fate/reference_commands.py."""
    from experiments.fate import reference_commands as rc
    for set_, arm, seed in rc.runs(sets):
        rel = (rc.run_dir(set_, arm, seed) / 'command.txt').relative_to(paths.work()).as_posix()
        out.put_bytes(rel, rc.command_text(set_, arm, seed).encode(), group,
                      ['repo:experiments/fate/reference_commands.py'],
                      'the executed reference command, paths under the work root')


def group_fate_commands(inp: Inputs, out: Outputs):
    """The reference runs of earlier studies: the energy-objective runs and the self-coupling core's runs in the
    adapted LARRY spaces."""
    from experiments.fate import reference_commands as rc
    reference_commands(out, 'fate_commands', rc.EARLIER_SETS)


def group_fate_run_commands(inp: Inputs, out: Outputs):
    """The fate pipeline's runs that the self-coupling modules' commands are checked against."""
    from experiments.fate import reference_commands as rc
    reference_commands(out, 'fate_run_commands', rc.FATE_RUN_SETS)


def group_toy(inp: Inputs, out: Outputs):
    """The update cap of the reported toy runs and the copy of the toy data build record."""
    rel, data = TOY_CAP
    out.put_bytes(rel, data, 'toy', ['repo:scripts/prepare_work.py'], 'the 4,000-update cap of the reported runs')
    src, dst = TOY_RECORD
    copy_published(inp, out, src, dst, 'toy', 'byte copy, record name')


def group_pool_view(inp: Inputs, out: Outputs):
    """The forecasting pipeline's pool view: byte copies of the published view files under the names its pool stage
    wrote, and the links to the full Veres and ZESTA representation directories."""
    for src, dst in POOL_VIEW:
        copy_published(inp, out, src, f'{POOL_ROOT}/{dst}', 'pool_view',
                       'byte copy' + (' (the released record, with repository paths)' if src.endswith('.json') else ''))
    for name, target in POOL_LINKS:
        out.put_link(f'{POOL_ROOT}/{name}', target, 'pool_view', ['group states'],
                     'link to the full representation directory, as the pool stage makes it')


def group_evaluation_sets(inp: Inputs, out: Outputs):
    """Byte copies of the three clone-fate evaluation sets, and the calibration module's record of two of them."""
    for src, dst in EVALUATION_SETS:
        copy_published(inp, out, src, dst, 'evaluation_sets')
    rel, names, first = EVALUATION_RECORD
    where = dict(EVALUATION_SETS)
    sources = [f'data:{src}' for src in (*names.values(), first)]
    if out.dry:
        out._record(rel, 'evaluation_sets', sources, 'record of the evaluation sets', None, None)
        return
    record = {'files': {name: str(paths.work(where[src]).resolve()) for name, src in names.items()},
              'digests': {name: inp.sha('data', src) for name, src in names.items()},
              'first_round_evalset_sha256': inp.sha('data', first), 'prepared_from': dict(names)}
    out.put_bytes(rel, (json.dumps(record, indent=1) + '\n').encode(), 'evaluation_sets', sources,
                  'record of the evaluation sets: their paths under the work root (absolute) and SHA-256, and the '
                  'digest of the first-round set (the fields load_evalsets reads)')


def group_technical_duplicates(inp: Inputs, out: Outputs):
    """Byte copies of the outputs of the technical-duplicate detection that the code reads."""
    src_dir, dst_dir, names = TECHNICAL_DUPLICATES
    for name in names:
        copy_published(inp, out, f'{src_dir}/{name}', f'{dst_dir}/{name}', 'technical_duplicates')


def group_adaptation_records(inp: Inputs, out: Outputs):
    """Byte copies of the s2xa adaptation records (released records: data.fit_digest and data.n_fit_cells as
    written)."""
    for src, dst in ADAPTATION_RECORDS:
        copy_published(inp, out, src, dst, 'adaptation_records', 'byte copy (the released record)')


def group_time_course_records(inp: Inputs, out: Outputs):
    """Byte copies of the further time courses' build and audit records."""
    for src_dir, dst_dir in STATES:
        if dst_dir.startswith(TIME_COURSE_ROOT):
            name = dst_dir.rsplit('/', 1)[1]
            copy_published(inp, out, f'{src_dir}/build.json', f'{dst_dir}/build.json', 'time_course_records',
                           'byte copy (the released record)')
            copy_published(inp, out, f'{src_dir}/audit.json', f'{TIME_COURSE_AUDIT}/{name}.json', 'time_course_records',
                           'byte copy (the released record)')


def group_second_lineage_states(inp: Inputs, out: Outputs):
    """Byte copies of the second lineage systems' states under the names of their representation directories."""
    for src_dir, dst_dir, cells in SECOND_LINEAGE:
        for src, dst in STATE_FILES:
            copy_published(inp, out, cells if src == 'cells.tsv' else f'{src_dir}/{src}', f'{dst_dir}/{dst}',
                           'second_lineage_states',
                           'byte copy' + (' (the released manifest, with repository paths)'
                                          if src == 'split_manifest.json' else ''))


def group_orthologs(inp: Inputs, out: Outputs):
    """Byte copy of the ortholog table."""
    copy_published(inp, out, *ORTHOLOGS, 'orthologs')


def group_record_fresh(inp: Inputs, out: Outputs):
    """The copy step after a fresh run of the fate pipeline: its exports (two folders) and its score files, in the
    record layout <record>/exports and <record>/out."""
    work = paths.work()
    found = {}
    for src_dir, dst_dir in FRESH_SOURCES:
        root = work / src_dir
        if not root.is_dir():
            if out.dry:
                out._record(f'{RECORD_DIR}/{dst_dir}/...', 'record_fresh', [f'work:{src_dir}/...'],
                            'byte copy (fresh output)', None, None)
                continue
            raise SystemExit(f'{root} is missing: run the fate pipeline first (experiments/fate/pipeline.py)')
        for src in sorted(p for p in root.rglob('*') if p.is_file() and not p.name.endswith('.tmp')):
            dst = f'{RECORD_DIR}/{dst_dir}/{src.relative_to(root).as_posix()}'
            if dst in found and file_sha256(found[dst]) != file_sha256(src):
                raise SystemExit(f'{found[dst]} and {src} both give {dst} with different content')
            found[dst] = src
    for dst, src in found.items():
        out.put_copy(dst, src, None, 'record_fresh', [f'work:{src.relative_to(work).as_posix()}'],
                     'byte copy (fresh output)')
    log(f'record: {len(found)} files under {work / RECORD_DIR} (fate_splits reads it with '
        f'CFMAIN_RS_REC={work / RECORD_DIR})')


RUN = {'encoder': group_encoder, 'states': group_states, 'fate_states': group_fate_states,
       'fate_ablation_states': group_fate_ablation_states, 'earlier_encoder_states': group_earlier_encoder_states,
       'fate_inputs': group_fate_inputs, 'dynamics': group_dynamics,
       'per_cell_fate': group_per_cell_fate, 'fate_commands': group_fate_commands, 'toy': group_toy,
       'pool_view': group_pool_view, 'evaluation_sets': group_evaluation_sets,
       'technical_duplicates': group_technical_duplicates, 'adaptation_records': group_adaptation_records,
       'time_course_records': group_time_course_records, 'second_lineage_states': group_second_lineage_states,
       'orthologs': group_orthologs, 'fate_run_commands': group_fate_run_commands, 'record_fresh': group_record_fresh}


# ------------------------------------------------------------------------------------------------ check


def check(inp: Inputs, groups) -> int:
    """Verify, without writing: every prepared file of the groups against the preparation manifest (sha256; for
    checkpoints also the content digest of the state dict) and every released source against its repository's
    manifest."""
    manifest_path = paths.work(MANIFEST_NAME)
    if not manifest_path.is_file():
        raise SystemExit(f'{manifest_path} is missing: nothing has been prepared')
    entries = json.loads(manifest_path.read_text())['files']
    bad, n = [], 0
    for rel, e in sorted(entries.items()):
        if e['group'] not in groups:
            continue
        n += 1
        path = paths.work(rel)
        if e.get('link') is not None:
            if not path.is_symlink() or os.readlink(path) != e['link']:
                bad.append(f'{rel}: not the link to {e["link"]}')
            elif not path.exists():
                bad.append(f'{rel}: the link target {e["link"]} is missing')
            continue
        if not path.is_file():
            bad.append(f'{rel}: missing')
            continue
        if file_sha256(path) != e['sha256']:
            bad.append(f'{rel}: sha256 differs from the preparation manifest')
        if e.get('state_dict_sha256') and weights.checkpoint_state_dict_sha256(path) != e['state_dict_sha256']:
            bad.append(f'{rel}: state-dict digest differs')
        for src in e['sources']:
            key, _, src_rel = src.partition(':')
            if key in ('data', 'weights'):
                try:
                    inp.sha(key, src_rel)
                except SystemExit as exc:
                    bad.append(f'{rel}: source {exc}')
    log(f'checked {n} prepared files of {", ".join(groups)}: {len(bad)} problems')
    for b in bad:
        print('  PROBLEM', b)
    return 1 if bad or not n else 0


# ------------------------------------------------------------------------------------------------ main


def versions() -> dict:
    out = {'python': sys.version.split()[0]}
    for name in ('numpy', 'pandas', 'pyarrow', 'torch', 'safetensors'):
        try:
            out[name] = importlib.import_module(name).__version__
        except ImportError:
            out[name] = None
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--only', action='append', choices=GROUPS, default=[], metavar='GROUP',
                    help=f'one of {", ".join(GROUPS)} (repeatable; default: {", ".join(DEFAULT_GROUPS)})')
    ap.add_argument('--manifest', type=Path, default=None,
                    help='release manifest (releases/*.json) to check the inputs against instead of the repositories\' '
                         'MANIFEST.sha256')
    ap.add_argument('--check', action='store_true', help='verify the prepared files and their sources; write nothing')
    ap.add_argument('--list', action='store_true', help='print what each group writes and from what; write nothing')
    args = ap.parse_args()
    groups = tuple(g for g in GROUPS if g in args.only) or DEFAULT_GROUPS
    inp = Inputs(args.manifest)
    log(f'data {inp.roots["data"]}; weights {inp.roots["weights"]}; work {paths.work()}; groups {", ".join(groups)}')
    if args.check:
        return check(inp, groups)
    out = Outputs(dry=args.list)
    torch_threads = os.environ.get('OMP_NUM_THREADS')
    if torch_threads and not args.list:
        import torch
        torch.set_num_threads(int(torch_threads))
    for g in groups:
        started = time.time()
        RUN[g](inp, out)
        log(f'{g}: {sum(1 for e in out.entries.values() if e["group"] == g)} files ({time.time() - started:.0f} s)')
    if args.list:
        for rel, e in sorted(out.entries.items()):
            print(f'{e["group"]:17s} {rel}  <-  {", ".join(e["sources"])}  [{e["conversion"]}]')
        return 0
    manifest_path = paths.work(MANIFEST_NAME)
    previous = json.loads(manifest_path.read_text())['files'] if manifest_path.is_file() else {}
    files = {rel: e for rel, e in previous.items() if e['group'] not in groups}
    files.update(out.entries)
    manifest = {'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'tool': 'scripts/prepare_work.py',
                'roots': {'data': str(inp.roots['data']), 'weights': str(inp.roots['weights']),
                          'work': str(paths.work())},
                'versions': versions(), 'groups_prepared': list(groups), 'files': dict(sorted(files.items()))}
    paths.work().mkdir(parents=True, exist_ok=True)
    tmp = manifest_path.with_name(MANIFEST_NAME + '.prepare-tmp')
    tmp.write_text(json.dumps(manifest, indent=1) + '\n')
    os.replace(tmp, manifest_path)
    log(f'{out.counts["written"]} files written, {out.counts["kept"]} kept; manifest {manifest_path}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
