#!/usr/bin/env python3
"""Statistical tests that the paper reports, one row per test, recomputed on the CPU from the released files.

The published list is results/statistical_tests/tests.tsv of the dataset repository; --check compares with it by default.

    python -m experiments.analyses.checks.statistical_tests --out DIR [--check TESTS_TSV] [--manuscript CHECKOUT --commit SHA]

Scope: every P value the paper prints, every comparison inside a printed upper bound (P <= x), every difference marked
with an asterisk (its 95% CI excludes zero) and every comparison whose difference and 95% CI the text gives, in numbers or
as the interval's place relative to zero ("CIs that include zero", "CI above zero"), whether or not the interval includes
zero. Claims that name no interval ("matched", "comparable", "did not change detectably") give no row; the coverage file
lists them. One row per test; reported_as says how the paper reports it (P printed, asterisk, 95% CI in words); a test
reported in several places is one row with several locations.

Inputs (CW_DATA: the dataset repository; a file listed in its MANIFEST.sha256 must match it):
  figures/values.json                       the stored values; the source column gives an entry by its key path
  supplementary_checks/fig2f_transfer_controls.json                                    frozen backbone adapter controls
  supplementary_checks/celltag_lambda03_results.json                                   CellTag-multi rounds (lambda = 0.3)
  readings/extended_data_fig1/per_cell_fate_stored_rows/out/encoders.json             encoder comparison (cross-check)
  results/per_cell_fate/larry/analysis/figure_exports/: larry-dist-day6.npz, larry-dist-day4.npz (per-source
      predictions), truth-larry.csv, larry-sources.csv, truth.json (the test clones), and ../scoring/population.json
      (row names): the bootstrap standard errors of the AUROC differences, and a cross-check of those of the
      information-gain differences
  code: experiments.fate.clone_fate_metrics (clone bootstrap weights, per-clone means, AUROC), as the scorer uses them.
A result file is written in the source column as '<path in the dataset>: <entry>'.

Outputs (--out): tests.tsv and check.json; with --manuscript (a git checkout of the manuscript source) also
coverage.tsv: every P value, bound, asterisk and CI sentence of the manuscript at --commit with its rows, checked against
them. With --check the list must equal the given tests.tsv value by value (numbers to 1e-12 relative, text exactly;
printed_check is the manuscript check and is compared only when --manuscript is given).

P values. p_one_sided is in the direction that Methods (Statistics) fixes in advance: scCouple, the named component or
pretraining improves the score; h1 writes it out, and a difference on the other side gets a one-sided P above 0.5. It is
'not applicable' where no direction is fixed (two starts of scCouple) or the test is two-sided by design (frozen
backbone). p_two_sided is given for every normal-approximation and t row. printed_p is what the paper prints, with its
side. An asterisk follows the 95% percentile bootstrap CI (or the paired t interval), not a P; at the boundary the two
can differ.
How the values without a stored counterpart are obtained (computed_here):
  normal approximation  z = difference / bootstrap s.e.; where the source holds the P but no s.e., z = Phi^-1(1 - P) with
                        the sign of the difference (exact, since that P is itself a normal approximation), and for the
  AUROC differences     s.e. = standard deviation of the 2,000 paired clone-bootstrap differences, from the per-source
                        predictions (the scorer's resamples; the recomputed difference and interval equal the stored ones).
  paired t              t = mean / (s.d. / sqrt(3)) over the three seed-paired differences, df 2.
  exact binomial        P(X >= k | n, 0.5) (stored); 95% Clopper-Pearson interval of k / n.
  resampling            two-sided P of 200 paired resamples and its Holm adjustment (stored); k = P (B + 1) / 2 - 1.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import subprocess
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import stats

from experiments.common import paths
from experiments.fate import clone_fate_metrics as CF

VALUES_REL = "figures/values.json"
F2F_REL = "supplementary_checks/fig2f_transfer_controls.json"
CS_REL = "supplementary_checks/celltag_lambda03_results.json"
ENC_REL = "readings/extended_data_fig1/per_cell_fate_stored_rows/out/encoders.json"
FX = "results/per_cell_fate/larry/analysis/figure_exports/"
POP_REL = "results/per_cell_fate/larry/analysis/scoring/population.json"
DIST_REL = {d: f"{FX}larry-dist-day{d}.npz" for d in (6, 4)}
BENCH = {"weinreb": "LARRY", "veres": "Veres", "zesta": "ZESTA"}
METHOD = {"pisde": "PI-SDE", "prescient": "PRESCIENT", "otcfm": "OT-CFM", "otmfm": "OT-MFM", "wfrmfm": "WFR-MFM"}
F4A = [("L-e", "scCouple (round 0)", "round2_minus_round0"), ("OT-CFM", "OT-CFM", "round2_minus_otcfm"),
       ("PRESCIENT", "PRESCIENT", "round2_minus_prescient"), ("PI-SDE", "PI-SDE", "round2_minus_pisde"),
       ("scDiffEq", "scDiffEq", None),
       ("CoSpar-SPD", "CoSpar (default)", "round2_minus_cospar_default")]
SNAPSHOT = {"OT-CFM", "PRESCIENT", "PI-SDE", "scDiffEq"}
DAY4 = [("OT-CFM", "OT-CFM", "round2_minus_otcfm"), ("PRESCIENT", "PRESCIENT", "round2_minus_prescient"),
        ("PI-SDE", "PI-SDE", "round2_minus_pisde"), ("scDiffEq", "scDiffEq", "round2_minus_scdiffeq"),
        ("CoSpar-SPD", "CoSpar (default)", "round2_minus_cospar_default")]
ABLATIONS = {1: "No self-coupling", 2: "Shuffled targets", 3: "Nearest-neighbour targets", 4: "Deterministic",
             5: "No rotation term", 6: "Sinkhorn divergence", 7: "No day 4", 8: "Count VAE encoder", 9: "No cell-cycle regression"}
IN_FIG5C = {1, 2, 4, 9}
ABL_IN_WORDS = {(3, "ig"), (5, "ig"), (6, "ig"), (8, "ig")}       # "the other four changes ... with paired 95% CIs that include zero"
ENCODER = {"s2xe": "Count splitting", "s1xe": "Count VAE", "s0rxe": "Gaussian reconstruction", "mkxe": "Masked genes"}   # as printed
K = 64                                      # samples per source behind each predicted class distribution
BOOT = "paired clone bootstrap, normal approximation"
COLS = ["test_id", "reported_as", "manuscript_location", "figure_panel", "comparison", "quantity", "unit", "n", "resampling_unit",
        "n_resamples", "test", "h1", "statistic_name", "statistic", "df", "effect_size", "ci95_low", "ci95_high", "ci_method",
        "asterisk", "p_one_sided", "p_two_sided", "p_adjusted", "adjustment_family", "printed_p", "printed_check", "source",
        "computed_here", "notes"]
NUMERIC = {"statistic", "df", "effect_size", "ci95_low", "ci95_high", "p_one_sided", "p_two_sided", "p_adjusted"}


# ------------------------------------------------------------------------------------------------ helpers

def keypath(keys) -> str:
    out = ""
    for k in keys:
        if isinstance(k, int):
            out += f"[{k}]"
        elif re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(k)):
            out += ("." if out else "") + str(k)
        else:
            out += f'["{k}"]'
    return out


def get(V, keys):
    x = V
    for k in keys:
        x = x[k]
    return x


def phi_sf(z):
    return float(stats.norm.sf(z))


def z_from_p(est, p_reg):
    """z of a stored one-sided normal-approximation P (either direction): sign of the difference times Phi^-1(1 - P_obs)."""
    return math.copysign(float(stats.norm.isf(min(p_reg, 1.0 - p_reg))), est)


def welch_t(xs, ys):
    """Unpaired Welch two-sample t-test over independent seed runs (xs - ys)."""
    a = np.asarray(xs, float)
    b = np.asarray(ys, float)
    m = float(a.mean() - b.mean())
    va, vb = float(a.var(ddof=1)), float(b.var(ddof=1))
    na, nb = len(a), len(b)
    se = math.sqrt(va / na + vb / nb)
    df = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    t = m / se
    h = float(stats.t.ppf(0.975, df)) * se
    return t, df, m, [m - h, m + h]


def paired_t(per_seed):
    d = np.asarray(per_seed, dtype=np.float64)
    n = len(d)
    m, sd = float(d.mean()), float(d.std(ddof=1))
    half = float(stats.t.ppf(0.975, n - 1)) * sd / math.sqrt(n)
    return m / (sd / math.sqrt(n)), n - 1, m, [m - half, m + half]


def holm_adjust(pvals):
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[idx]))
        adj[idx] = running
    return adj


def binom_p(k, n):
    return float(stats.binom.sf(k - 1, n, 0.5))


def clopper_pearson(k, n):
    lo = 0.0 if k == 0 else float(stats.beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(0.975, k + 1, n - k))
    return [lo, hi]


def sig_round(x, printed: str) -> bool:
    """Does x round to the printed number ('0.0083', '7.1e-4', '1.0e-4', '0.10', '0.66')?"""
    s = printed.replace("−", "-")
    if "e" in s:
        mant, _ = s.split("e")
        digits = len(mant.replace("-", "").replace(".", "")) if "." in mant else 1
        return float(f"{x:.{digits - 1}e}") == float(s)
    dec = len(s.split(".")[1]) if "." in s else 0
    return round(x, dec) == round(float(s), dec)


def ceil_round(x, printed: str) -> bool:
    """Is the printed number x rounded up at its printed precision (a bound written as the smallest such number >= x)?"""
    s = printed.replace("−", "-")
    if "e" in s:
        mant, ex = s.split("e")
        digits = len(mant.replace("-", "").replace(".", "")) if "." in mant else 1
        step = 10.0 ** (int(ex) - (digits - 1))
    else:
        step = 10.0 ** -(len(s.split(".")[1]) if "." in s else 0)
    return math.isclose(math.ceil(x / step - 1e-9) * step, float(s), rel_tol=1e-9)


def tex_number(s: str) -> str:
    """'$9.0\\times10^{-4}$' -> '9.0e-4'; '0.10' -> '0.10'."""
    s = s.strip().strip("$").strip()
    m = re.fullmatch(r"([0-9.]+)\s*\\times\s*10\^\{(-?\d+)\}", s)
    return f"{m.group(1)}e{m.group(2)}" if m else s


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def num(x):
    return float(x) if x not in ("", "nan", "NaN", "None") else math.nan


class Data:
    """The released files this check reads, each checked against the dataset's MANIFEST.sha256 where it is listed."""

    def __init__(self):
        man = paths.data("MANIFEST.sha256")
        self.listed = ({ln.split(None, 1)[1].strip(): ln.split()[0] for ln in man.read_text().splitlines() if ln.strip()}
                       if man.exists() else {})
        self.read = {}

    def path(self, rel: str) -> Path:
        p = paths.data(rel)
        h = sha256(p)
        if rel in self.listed and self.listed[rel] != h:
            raise SystemExit(f"{rel}: SHA-256 {h[:12]} is not the one in MANIFEST.sha256")
        self.read[rel] = h
        return p

    def json(self, rel: str):
        return json.loads(self.path(rel).read_text())


# ------------------------------------------------------------------------------------------------ per-source predictions

class Clones:
    """Per-source predictions of the main chains and the test clones, read as the scorer reads them: per-clone means of
    the information gain at days 6 and 4, and the Neu vs Mo AUROC over the 168 day-6 sources with neutrophil or monocyte
    relatives (label: the clone's Neu / (Neu + Mo) above 0.5; score: (K p_Neu + 1) / (K (p_Neu + p_Mo) + 2)); paired
    clone-bootstrap resamples of CF.bootstrap_weights, the same for every row."""

    def __init__(self, data: Data):
        truth, sources = read_csv(data.path(FX + "truth-larry.csv")), read_csv(data.path(FX + "larry-sources.csv"))
        if [r["metadata_row"] for r in truth] != [r["metadata_row"] for r in sources]:
            raise SystemExit("truth and source tables are not in the same order")
        tj = data.json(FX + "truth.json")
        self.classes = tj["weinreb_prior"]["day6"]["classes"]
        self.neu, self.mo = self.classes.index("Neutrophil"), self.classes.index("Monocyte")
        self.Z = {d: np.load(data.path(DIST_REL[d])) for d in (6, 4)}
        for d in (6, 4):
            if [str(c) for c in self.Z[d]["classes"]] != list(self.classes):
                raise SystemExit(f"day {d}: class order of the predictions differs")
        self.star = data.json(POP_REL)["lambda"]["star_map"]
        self.ctx = {}
        for d in (6, 4):
            scored = np.array([r[f"scored_day{d}"] == "True" for r in truth])
            q = np.array([[num(r[f"q_day{d}_{c}"]) for c in self.classes] for r in truth])
            unit = np.array([int(r[f"clone_unit_day{d}"]) for r in truth])
            idx = np.flatnonzero(scored)
            pos = unit[idx]
            n = int(pos.max()) + 1
            if sorted(set(pos.tolist())) != list(range(n)) or not np.isfinite(q[idx]).all():
                raise SystemExit(f"day {d}: clone units or relative counts are incomplete")
            self.ctx[d] = {"idx": idx, "q": q[idx], "pos": pos, "n": n, "weights": CF.bootstrap_weights(n),
                           "prior": np.array(tj["weinreb_prior"][f"day{d}"]["prior_hat"], dtype=np.float64)}
        neu_share = np.array([num(r["clone_neu_fraction"]) for r in truth])
        nm168 = np.array([r["neu_mo_168"] == "True" for r in sources])
        c6 = self.ctx[6]
        nm = nm168[c6["idx"]]
        self.src168, pos168 = c6["idx"][nm], c6["pos"][nm]
        if len(self.src168) != 168 or not np.array_equal(np.sort(self.src168), np.flatnonzero(nm168)):
            raise SystemExit("the 168 AUROC sources are not the day-6 sources with neutrophil or monocyte relatives")
        self.label168 = (neu_share[self.src168] > 0.5).astype(int)
        self.W168 = c6["weights"][:, pos168]
        self.cache = {}

    def row(self, logical):
        return self.star.get(logical, logical)

    def seeds(self, day, key):
        out = sorted({k.split("|")[1] for k in self.Z[day].files if k.startswith(key + "|") and k.endswith("|calibrated")})
        if not out:
            raise SystemExit(f"day {day}: no predictions for {key}")
        return out

    def clone_ig(self, day, key):
        c = self.ctx[day]
        out = []
        for s in self.seeds(day, key):
            p = np.asarray(self.Z[day][f"{key}|{s}|calibrated"], dtype=np.float64)[c["idx"]]
            lg = c["q"] * (np.log(p) - np.log(c["prior"])[None, :])
            out.append(np.stack([CF.per_clone(lg[:, k], c["pos"], c["n"]) for k in range(len(self.classes))], 1))
        return np.mean(out, 0).sum(1)

    def ig_test(self, day, a, b):
        c = self.ctx[day]
        diff = self.clone_ig(day, a) - self.clone_ig(day, b)
        boot = c["weights"] @ diff / c["n"]
        if not np.isfinite(boot).all():
            raise SystemExit(f"IG day {day} {a} - {b}: bootstrap resamples not finite")
        return {"estimate": float(diff.mean()), "se": float(boot.std(ddof=1)),
                "ci95": [float(x) for x in np.quantile(boot, [0.025, 0.975])]}

    def auroc_boot(self, key):
        if key not in self.cache:
            est, boots = [], []
            for s in self.seeds(6, key):
                sm = np.asarray(self.Z[6][f"{key}|{s}|smoothed"], dtype=np.float64)
                p = np.clip((67.0 * sm - 0.5) / 64.0, 0.0, None)          # smoothed = (64 p + 0.5) / 67
                if np.abs(K * p - np.round(K * p)).max() < 1e-4:            # 64 samples: counts back exactly
                    p = np.round(K * p) / K
                p = p[self.src168]
                sc = (K * p[:, self.neu] + 1.0) / (K * (p[:, self.neu] + p[:, self.mo]) + 2.0)
                est.append(CF.auroc(self.label168, sc))
                boots.append([CF.auroc(self.label168, sc, self.W168[b]) for b in range(self.W168.shape[0])])
            self.cache[key] = (float(np.mean(est)), np.mean(np.asarray(boots), 0))
        return self.cache[key]

    def auroc_test(self, a, b):
        (ea, ba), (eb, bb) = self.auroc_boot(a), self.auroc_boot(b)
        d = ba - bb
        if not np.isfinite(d).all():
            raise SystemExit(f"AUROC {a} - {b}: bootstrap resamples not finite")
        return {"estimate": ea - eb, "se": float(d.std(ddof=1)), "ci95": [float(x) for x in np.quantile(d, [0.025, 0.975])]}


# ------------------------------------------------------------------------------------------------ manuscript (optional)

def manuscript(checkout: Path, commit: str):
    files = subprocess.run(["git", "-C", str(checkout), "ls-tree", "-r", "--name-only", commit], capture_output=True,
                           text=True, check=True).stdout.split()
    tex = {f: subprocess.run(["git", "-C", str(checkout), "show", f"{commit}:{f}"], capture_output=True, text=True,
                             check=True).stdout
           for f in files if re.fullmatch(r"(legends|sections)/[^/]+\.tex|si\.tex", f)}
    pages = {}
    with tempfile.TemporaryDirectory() as tmp:
        for f in files:
            if re.fullmatch(r"figures/[^/]+\.pdf", f):
                pdf = Path(tmp) / Path(f).name
                pdf.write_bytes(subprocess.run(["git", "-C", str(checkout), "show", f"{commit}:{f}"], capture_output=True,
                                               check=True).stdout)
                pages[Path(f).stem] = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True,
                                                     text=True, check=True).stdout
    return tex, pages


def tex_p_tokens(tex):
    """Every printed P value in the tex: (file, line, token as printed, number, kind). A P list such as
    '($P = 1.0\\times10^{-4}$, $1.5\\times10^{-4}$, 0.10 and 0.66)' yields one token per number."""
    out = []
    for f, t in tex.items():
        for i, ln in enumerate(t.splitlines(), 1):
            for m in re.finditer(r"\$\s*P\s*(=|\\leq?|<)\s*([^$]+)\$", ln):
                rel, first = m.group(1), m.group(2).strip()
                if rel == "<":
                    continue                                    # Methods: 'a one-sided $P<0.05$ can accompany ...' (no test)
                kind = "bound" if rel.startswith("\\le") else "value"
                out.append((f, i, m.group(0), tex_number(first), kind))
                # numbers that continue the same P list, up to the end of the enclosing parenthesis, ';' or the sentence
                rest, depth, end = ln[m.end():], 0, None
                for j, ch in enumerate(rest):
                    if ch == "(":
                        depth += 1
                    elif ch == ")":
                        if depth == 0:
                            end = j
                            break
                        depth -= 1
                    elif depth == 0 and (ch == ";" or (ch == "." and (j + 1 == len(rest) or rest[j + 1] == " "))
                                         or rest.startswith("$P", j)):
                        end = j
                        break
                window = rest[:end] if end is not None else rest
                for n in re.finditer(r"(?:,|\band\b)\s*(\$[0-9.]+\s*\\times\s*10\^\{-?\d+\}\$|(?<![\d.])0\.\d+(?![\d.]))", window):
                    out.append((f, i, n.group(1), tex_number(n.group(1)), "value (list)"))
    return out


def page_stars(pages):
    return {p: re.findall(r"[+−-]?\d*\.\d+\*", t) for p, t in pages.items() if re.search(r"\d\*", t)}


# ------------------------------------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=paths.work("statistical_tests"), help="output folder")
    ap.add_argument("--check", type=Path, default=paths.data("results", "statistical_tests", "tests.tsv"),
                    help="a tests.tsv the computed list must equal (default: the list the dataset repository publishes)")
    ap.add_argument("--manuscript", type=Path, help="git checkout of the manuscript source (adds coverage.tsv)")
    ap.add_argument("--commit", help="the manuscript commit (with --manuscript)")
    args = ap.parse_args()
    if bool(args.manuscript) != bool(args.commit):
        ap.error("--manuscript and --commit go together")
    np.seterr(all="ignore")      # numpy with Apple's Accelerate warns spuriously in matmul; every bootstrap result is checked finite
    data = Data()
    V = data.json(VALUES_REL)
    clones = Clones(data)
    tex, pages = manuscript(args.manuscript, args.commit) if args.manuscript else (None, None)
    rows, fail, mismatch = [], [], []

    def row(**kw):
        """One test. kind normal (statistic = z), t (statistic = t, df), binomial (p_one_sided given) or resampling
        (p_two_sided, p_adjusted given); dir = +1 / -1 when H1 is group_1 - group_2 > 0 / < 0, None when no direction is
        fixed in advance. p_reg: a stored one-sided P (either direction); the row's one-sided P must equal it or its
        complement, and is then the stored number."""
        for k, v in (("printed", []), ("stars", []), ("text", []), ("cat", "main"), ("notes", ""), ("computed_here", ""),
                     ("p_reg", None), ("p_adjusted", ""), ("adjustment", "none"), ("df", "not applicable"), ("dir", None)):
            kw.setdefault(k, v)
        kind, d = kw["kind"], kw["dir"]
        if "g1" in kw:      # the two names as the pages print them; h1 uses the same two names
            kw["comparison"] = f"{kw['g1']} − {kw['g2']}{kw.get('qual', '')}"
            if d:
                kw["h1"] = f"{kw['g1']} {'higher' if d > 0 else 'lower'} than {kw['g2']}"
        if kind == "normal":
            z = kw["statistic"]
            kw["p_one_sided"] = phi_sf(d * z) if d else "not applicable"
            kw["p_two_sided"] = 2.0 * phi_sf(abs(z))
        elif kind == "t":
            t, df = kw["statistic"], kw["df"]
            kw["p_one_sided"] = float(stats.t.sf(d * t, df)) if d else "not applicable"
            kw["p_two_sided"] = 2.0 * float(stats.t.sf(abs(t), df))
        elif kind == "binomial":
            kw["p_two_sided"] = "not applicable"
        elif kind == "resampling":
            kw["p_one_sided"] = "not applicable"
        reg = kw["p_reg"]
        if reg is not None and isinstance(kw["p_one_sided"], float):
            hit = next((c for c in (reg, 1.0 - reg) if math.isclose(c, kw["p_one_sided"], rel_tol=1e-9, abs_tol=1e-300)), None)
            if hit is None:
                fail.append(f"{kw['id']}: one-sided P {kw['p_one_sided']:.6g} is neither the stored {reg:.6g} nor its complement")
            else:
                kw["p_one_sided"] = hit
        rows.append(kw)
        return kw

    def ig_check(day, a, b, z, est):
        """Cross-check of a z obtained from a stored P against the bootstrap s.e. recomputed from the predictions."""
        got = clones.ig_test(day, a, b)
        if abs(got["estimate"] - est) > 1e-7:
            fail.append(f"IG day {day} {a} - {b}: recomputed difference off by {abs(got['estimate'] - est):.1e}")
        elif abs(z - est / got["se"]) > 1e-4 * abs(z):
            fail.append(f"IG day {day} {a} - {b}: z from the stored P differs from difference / recomputed s.e.")

    def auroc_se(a, b, cell):
        got = clones.auroc_test(a, b)
        if abs(got["estimate"] - cell["value"]) > 1e-6 or max(abs(x - y) for x, y in zip(got["ci95"], cell["ci95"])) > 1e-6:
            fail.append(f"AUROC {a} - {b}: the recomputed difference and interval are not the stored ones")
        return got["se"]

    FROM_P = ("z = Φ⁻¹(1 − P) with the sign of the difference, P = the one-sided P at the source entry (itself a normal "
              "approximation, so the inversion is exact)")
    AUROC_HOW = ("z = difference / bootstrap s.e.; s.e. {se:.6g} = standard deviation of the 2,000 paired clone-bootstrap AUROC "
                 "differences, recomputed from the per-source predictions (" + DIST_REL[6] + ")")
    r2 = clones.row("D1-r2")

    # ---------------------------------------------------------------- A. Fig. 2a: scCouple against the best published model (unpaired Welch t)
    for b, bname in BENCH.items():
        R = V["long_horizon"]["readings"][b]
        best_key = R["best_baseline"]["energy"] if isinstance(R["best_baseline"], dict) else R["best_baseline"]
        best = METHOD[best_key]
        best_seeds = V["long_horizon"]["methods"][best_key][b]["per_seed"]
        for arm_key, label in (("pretrained", "scCouple (pretrained)"), ("scratch", "scCouple (from scratch)")):
            sc_seeds = V["long_horizon"]["methods"][arm_key][b]["per_seed"]
            t, df, m, ci = welch_t(sc_seeds, best_seeds)
            row(id=f"F2a-{b}-{'pt' if arm_key == 'pretrained' else 'sc'}", panel="Fig. 2a",
                g1=label, g2=best, qual=f", best published model on {bname}", quantity="energy distance to test cells, mean over later times",
                unit="energy distance (unitless)", n="3 independent seeds per method", resampling_unit="none",
                n_resamples="not applicable", test="unpaired Welch t-test over seeds", kind="t", dir=-1,
                statistic_name="t", statistic=t, df=df, effect=m, ci=ci, ci_method="95% unpaired Welch t interval",
                source=f"long_horizon.methods.{arm_key}.{b}.per_seed vs long_horizon.methods.{best_key}.{b}.per_seed",
                printed=[("legends/fig2.tex", 3, "$P \\leq 0.0045$")],
                computed_here="Unpaired Welch two-sample t-test over the three independent seed energy distances per method "
                              "(Welch-Satterthwaite df); exact one-sided and two-sided P from the t distribution")

    # ---------------------------------------------------------------- A2. Fig. 2b & Supplementary Table 3: six further time courses (unpaired Welch t)
    SUPP_LABELS = {
        "watermelon": "Watermelon", "notch1wt": "NOTCH1 wild type", "notch1ko": "NOTCH1 knockout",
        "emt": "EMT", "renge": "RENGE", "mosta": "MOSTA",
    }
    for ds_key, ds_label in SUPP_LABELS.items():
        ds_methods = V["suppds"]["datasets"][ds_key]["methods"]
        pub_keys = [k for k in ds_methods if k not in ("pretrained", "scratch")
                    and ds_methods[k].get("per_seed") and all(x is not None and math.isfinite(x) for x in ds_methods[k]["per_seed"])]
        best_key = min(pub_keys, key=lambda k: float(np.mean(ds_methods[k]["per_seed"])))
        best = METHOD.get(best_key, best_key)
        best_seeds = ds_methods[best_key]["per_seed"]
        for arm_key, label in (("pretrained", "scCouple (pretrained)"), ("scratch", "scCouple (from scratch)")):
            sc_seeds = ds_methods[arm_key]["per_seed"]
            t, df, m, ci = welch_t(sc_seeds, best_seeds)
            row(id=f"F2b-{ds_key}-{'pt' if arm_key == 'pretrained' else 'sc'}", panel="Fig. 2b and Supplementary Table 3",
                g1=label, g2=best, qual=f", best published model on {ds_label}", quantity="energy distance to test cells, mean over later times",
                unit="energy distance (unitless)", n="3 independent seeds per method", resampling_unit="none",
                n_resamples="not applicable", test="unpaired Welch t-test over seeds", kind="t", dir=-1,
                statistic_name="t", statistic=t, df=df, effect=m, ci=ci, ci_method="95% unpaired Welch t interval",
                source=f"suppds.datasets.{ds_key}.methods.{arm_key}.per_seed vs suppds.datasets.{ds_key}.methods.{best_key}.per_seed",
                printed=[],
                computed_here="Unpaired Welch two-sample t-test over the three independent seed energy distances per method "
                              "(Welch-Satterthwaite df); exact one-sided and two-sided P from the t distribution")

    # ---------------------------------------------------------------- B. Fig. 2f and Supplementary Note 3: frozen backbone controls (paired t + Holm)
    f2f = data.json(F2F_REL)
    bench_keys = list(BENCH.keys())
    for ctrl_id, ctrl_key, ctrl_label, in_legend in (
            ("adapter_only", "PT - identity (energy)", "Adapter only", True),
            ("random_nocurl", "PT - R_nocurl_sigma_matched (energy)", "Random (no rotation)", False),
            ("random_full", "PT - R (energy)", "Random (full)", False)):
        stats_by_b = {}
        p2_list = []
        for b in bench_keys:
            c = f2f["benches"][b]["contrasts_PT_minus_control"][ctrl_key]
            t, df, m, ci = paired_t(c["diff_per_seed"])
            p2 = 2.0 * float(stats.t.sf(abs(t), df))
            if abs(m - c["diff_mean"]) > 1e-12 or abs(p2 - c["paired_p_two_sided"]) > 1e-11:
                fail.append(f"frozen {b} {ctrl_id}: paired t differs from {F2F_REL}")
            stats_by_b[b] = (t, df, m, ci)
            p2_list.append(p2)
        p_adj_list = holm_adjust(p2_list)
        for b, p_adj in zip(bench_keys, p_adj_list):
            bname = BENCH[b]
            t, df, m, ci = stats_by_b[b]
            printed = [("legends/fig2.tex", 8, "$P = 0.034$")] if (in_legend and b in ("veres", "zesta")) else []
            row(id=f"F2f-{b}-{ctrl_id}", panel="Fig. 2f",
                g1="Frozen backbone, Pretrained", g2=ctrl_label, qual=f", {bname}",
                quantity="energy distance to test cells, mean over later times", unit="energy distance (unitless)",
                n="3 seeds (seed k paired with seed k)", resampling_unit="none", n_resamples="not applicable",
                test="two-sided paired t-test over 3 seeds with Holm adjustment across 3 time courses",
                kind="t", dir=-1, statistic_name="t", statistic=t, df=df, effect=m, ci=ci,
                ci_method="95% paired t interval (df 2)", p_adjusted=p_adj,
                adjustment="Holm across the three time courses (LARRY, Veres, ZESTA)",
                source=f'{F2F_REL}: benches.{b}.contrasts_PT_minus_control["{ctrl_key}"]',
                printed=printed,
                computed_here="t = mean / (s.d. / √3) over the three per-seed differences (diff_per_seed), df 2; Holm step-down adjustment of two-sided P across the three time courses")

    # ---------------------------------------------------------------- C, D. Fig. 4a: round 2 against each row (IG, AUC)
    for logical, name, key in F4A:
        for metric in ("calibrated_ig", "auroc"):
            keys = ["fate_contrasts", "scdiffeq_table1_only", f"round2_minus_scdiffeq|{metric}"] if key is None else ["fate_contrasts", metric, key]
            cell = get(V, keys)
            printed = []
            if metric == "calibrated_ig" and (logical == "L-e" or logical in SNAPSHOT):
                printed.append(("legends/fig4.tex", 3, "$P \\leq 0.030$"))
                if logical in SNAPSHOT:
                    printed.append(("sections/results.tex", 40, "$P\\leq0.030$"))
            excl = cell["ci95"][0] > 0 or cell["ci95"][1] < 0
            stars = [("fig4", f"{cell['value']:+.3f}".replace("-", "−") + "*")] if excl else []
            if not printed and not stars:
                continue
            if metric == "calibrated_ig":
                z = z_from_p(cell["value"], cell["p_one_sided"])
                ig_check(6, r2, clones.row(logical), z, cell["value"])
                how, reg = FROM_P + "; P (two-sided) = 2Φ(−|z|)", cell["p_one_sided"]
            else:
                se = auroc_se(r2, clones.row(logical), cell)
                z = cell["value"] / se
                how, reg = AUROC_HOW.format(se=se) + "; P = Φ(−z) one-sided, 2Φ(−|z|) two-sided", None
            notes = ""
            if logical == "CoSpar-SPD" and metric == "calibrated_ig":
                p1 = phi_sf(z)
                notes = ("the Results also say scCouple (round 2) outperformed CoSpar (default); the bound "
                         f"P <= 0.030 is read as covering the four snapshot baselines, and it holds for this row as well (one-sided P {p1:.3g})")
                if p1 > 0.030:
                    mismatch.append(f"sections/results.tex:40 $P\\leq0.030$: one-sided P of round 2 − {name} is {p1:.4g}")
            row(id=f"F4a-{metric}-{logical}", panel="Fig. 4a", g1="scCouple (round 2)", g2=name,
                quantity=("information gain, day 6" if metric == "calibrated_ig" else "AUC, neutrophil- vs monocyte-biased clones, day 6"),
                unit=("nats per clonal relative" if metric == "calibrated_ig" else "AUC (unitless)"),
                n=("230 test clones" if metric == "calibrated_ig" else "168 progenitors (in their test clones)"),
                resampling_unit="test clones (paired)", n_resamples=2000, test=BOOT,
                kind="normal", dir=1, statistic_name="z = difference / bootstrap s.e.", statistic=z, effect=cell["value"],
                ci=cell["ci95"], ci_method="95% paired percentile bootstrap over test clones", p_reg=reg, source=keypath(keys),
                printed=printed, stars=stars, computed_here=how, notes=notes)

    # ---------------------------------------------------------------- E. Fig. 4c: correlations, round 2 against WOT (default) and the snapshot baselines
    for setname, keys0, by in (("Cd34+ progenitors", ["fate_splits", "larry", "Cd34+"], "clones"),
                               ("day-2 progenitors", ["fate_splits", "larry", "all"], "clones"),
                               ("CoSpar's cells", ["fate_splits", "cospar"], "cells")):
        blk = get(V, keys0)
        for other in ("WOT (default)", "OT-CFM", "PRESCIENT", "PI-SDE", "scDiffEq"):
            keys = keys0 + ["diff", f"round 2 - {other}"]
            cell = get(V, keys)
            row(id=f"F4c-{keys0[-1]}-{other}", panel="Fig. 4c", g1="scCouple (round 2)", g2=other,
                quantity=f"Pearson correlation with clonal fate bias, {setname}", unit="Pearson r (unitless)",
                n=f"{blk['n_cells']} {'cells' if by == 'cells' else 'progenitors'} in {blk['n_clones']} clones",
                resampling_unit=("cells (CoSpar's set)" if by == "cells" else "clones (paired)"), n_resamples=cell.get("n_boot", 2000),
                test="paired bootstrap, normal approximation", kind="normal", dir=1,
                statistic_name="z = difference / bootstrap s.e.", statistic=cell["value"] / cell["se"], effect=cell["value"],
                ci=cell["ci95"], ci_method=f"95% paired percentile bootstrap over {by}", p_reg=cell["p_one_sided"],
                source=keypath(keys), printed=[("legends/fig4.tex", 5, "$P \\leq 7.1\\times10^{-4}$")],
                computed_here="z = difference / s.e., both at the source entry; P (two-sided) = 2Φ(−|z|)")

    # ---------------------------------------------------------------- F. Fig. 5b: pretrained against from scratch at round 0
    for day, tok in ((6, "$P = 0.0027$"), (4, "$9.0\\times10^{-4}$")):
        keys = ["pretrained_start", f"day{day}", "differences", "PT-r0 - L-e", "calibrated_ig"]
        cell = get(V, keys)
        z = z_from_p(cell["value"], cell["p_one_sided"])
        ig_check(day, "PT-r0", "L-e", z, cell["value"])
        row(id=f"F5b-day{day}", panel="Fig. 5b", g1="scCouple (round 0, pretrained start)", g2="scCouple (round 0)",
            quantity=f"information gain, day {day}", unit="nats per clonal relative", n=("230" if day == 6 else "283") + " test clones",
            resampling_unit="test clones (paired)", n_resamples=2000, test=BOOT,
            kind="normal", dir=1, statistic_name="z = difference / bootstrap s.e.", statistic=z, effect=cell["value"], ci=cell["ci95"],
            ci_method="95% paired percentile bootstrap over test clones", p_reg=cell["p_one_sided"], source=keypath(keys),
            printed=[("legends/fig5.tex", 4, tok)], computed_here=FROM_P + "; P (two-sided) = 2Φ(−|z|)")

    # ---------------------------------------------------------------- G-J. Fig. 5c and Extended Data Fig. 7c: ablations against round 1
    AB = V["ablation"]
    r1 = AB[0]["score_row"]
    for i, name in ABLATIONS.items():
        a = AB[i]
        for metric, keyname in (("ig", "delta"), ("auc", "auroc_minus_round1"), ("r", "r_larry_all_minus_round1"), ("ed", "pop_ed_minus_round1")):
            if keyname not in a:
                continue
            keys = ["ablation", i, keyname]
            cell = a[keyname]
            excl = cell["ci95"][0] > 0 or cell["ci95"][1] < 0
            printed = [("sections/si_notes.tex", 48, "$P=0.040$")] if (metric == "ig" and i == 7) else []
            in_words = (i, metric) in ABL_IN_WORDS
            if not excl and not printed and not in_words:
                continue
            shown = f"{cell['value']:+.3f}".replace("-", "−") + "*"
            stars = ([("edfig7", shown)] + ([("fig5", shown)] if i in IN_FIG5C and metric in ("ig", "ed") else [])) if excl else []
            common = dict(id=f"ED7d-{i}-{metric}", panel="Extended Data Fig. 7c" + (" and Fig. 5c" if i in IN_FIG5C and metric in ("ig", "ed") else ""),
                          g1=name, g2="scCouple (round 1)", source=keypath(keys), stars=stars, printed=printed, effect=cell["value"],
                          cat=("ci_words" if in_words and not (excl or printed) else "main"))
            if metric == "ed":
                t, df, m, ci = paired_t(cell["per_seed"])
                if abs(m - cell["value"]) > 1e-12 or max(abs(x - y) for x, y in zip(ci, cell["ci95"])) > 1e-9:
                    fail.append(f"ablation {name} energy: paired t interval differs from values.json")
                row(quantity="energy distance to day-6 test cells (population)", unit="energy distance (unitless)",
                    n="3 seeds (seed k paired with seed k)", resampling_unit="none", n_resamples="not applicable", test="paired t over seeds",
                    kind="t", dir=1,
                    statistic_name="t", statistic=t, df=df, ci=cell["ci95"], ci_method="95% paired t interval (df 2)",
                    computed_here="t = mean / (s.d. / √3) over the three per-seed differences (per_seed at the source entry), df 2; "
                                  "P from the t distribution", **common)
                continue
            if metric == "ig":
                z = z_from_p(cell["value"], cell["p_one_sided"])
                ig_check(6, a["score_row"], r1, z, cell["value"])
                how, reg = FROM_P + "; P (two-sided) = 2Φ(−|z|)", cell["p_one_sided"]
                qty, unit, n, by = "information gain, day 6", "nats per clonal relative", "230 test clones", "test clones (paired)"
            elif metric == "auc":
                se = auroc_se(a["score_row"], r1, cell)
                z = cell["value"] / se
                how, reg = AUROC_HOW.format(se=se) + "; P = Φ(z) one-sided (H1 below zero), 2Φ(−|z|) two-sided", None
                qty, unit, n, by = "AUC, neutrophil- vs monocyte-biased clones, day 6", "AUC (unitless)", "168 progenitors", "test clones (paired)"
            else:
                z = cell["value"] / cell["se"]
                how, reg = "z = difference / s.e., both at the source entry; P (two-sided) = 2Φ(−|z|)", cell["p_one_sided"]
                qty, unit, n, by = ("Pearson correlation with clonal fate bias, day-2 progenitors", "Pearson r (unitless)",
                                    "331 progenitors in 290 clones", "clones (paired)")
            row(quantity=qty, unit=unit, n=n, resampling_unit=by, n_resamples=2000, test=BOOT,
                kind="normal", dir=-1,
                statistic_name="z = difference / bootstrap s.e.", statistic=z, ci=cell["ci95"],
                ci_method="95% paired percentile bootstrap over clones", p_reg=reg, computed_here=how, **common)

    # ---------------------------------------------------------------- K. Fig. 6d: round 2 against round 0 by kind of relatives
    G = V["clone_group_gain"]["by_relatives"]
    for g, gname, tok in (("Mo only", "Monocyte, no neutrophil", "$P = 1.0\\times10^{-4}$"), ("neither", "Neither", "$1.5\\times10^{-4}$"),
                          ("Neu only", "Neutrophil, no monocyte", "0.10"), ("both Neu and Mo", "Both", "0.66")):
        keys = ["clone_group_gain", "by_relatives", g, "gain"]
        cell = get(V, keys)
        z = cell["value"] / cell["se"]
        if abs(2.0 * phi_sf(abs(z)) - cell["p_two_sided"]) > 1e-12:
            fail.append(f"Fig. 6d {g}: two-sided P differs from values.json")
        excl = cell["ci95"][0] > 0 or cell["ci95"][1] < 0
        row(id=f"F6d-{g.replace(' ', '_')}", panel="Fig. 6d", g1="scCouple (round 2)", g2="scCouple (round 0)",
            quantity=f"information gain, day 6, clones with relatives: {gname}", unit="nats per clonal relative",
            n=f"{G[g]['n_clones']} test clones ({G[g]['n_progenitors']} progenitors)", resampling_unit="test clones (paired)",
            n_resamples=V["clone_group_gain"]["bootstrap"]["n_boot"], test=BOOT,
            kind="normal", dir=1, statistic_name="z = difference / bootstrap s.e.", statistic=z, effect=cell["value"], ci=cell["ci95"],
            ci_method="95% paired percentile bootstrap over test clones", p_reg=cell["p_one_sided"], source=keypath(keys),
            printed=[("legends/fig6.tex", 5, tok)], stars=([("fig6", f"{cell['value']:+.3f}*")] if excl else []),
            computed_here="z = difference / s.e., both at the source entry")

    # ---------------------------------------------------------------- L. Fig. 6e: round 2 against the marker score
    for metric, keys, qty, unit, n, tok in (
            ("ig", ["marker_baseline", "differences", "round2_minus_marker", "calibrated_ig_day6"], "information gain, day 6",
             "nats per clonal relative", "230 test clones", "$P = 4.1\\times10^{-5}$"),
            ("auc", ["marker_baseline", "differences", "round2_minus_marker", "auroc"], "AUC, neutrophil- vs monocyte-biased clones, day 6",
             "AUC (unitless)", "168 progenitors", "0.015"),
            ("r", ["marker_baseline", "larry_all", "differences", "round2_minus_marker", "r"], "Pearson correlation with clonal fate bias, day-2 progenitors",
             "Pearson r (unitless)", "331 progenitors in 290 clones", "$8.9\\times10^{-4}$")):
        cell = get(V, keys)
        row(id=f"F6e-{metric}", panel="Fig. 6e", g1="scCouple (round 2)", g2="Marker genes", quantity=qty, unit=unit, n=n,
            resampling_unit="test clones (paired)" if metric != "r" else "clones (paired)", n_resamples=2000, test=BOOT,
            kind="normal", dir=1, statistic_name="z = difference / bootstrap s.e.",
            statistic=cell["value"] / cell["se"], effect=cell["value"], ci=cell["ci95"], ci_method="95% paired percentile bootstrap over clones",
            p_reg=cell["p_one_sided"], source=keypath(keys), printed=[("legends/fig6.tex", 6, tok)],
            stars=[("fig6", f"{cell['value']:+.3f}*")], computed_here="z = difference / s.e., both at the source entry; P (two-sided) = 2Φ(−|z|)")

    # ---------------------------------------------------------------- M. Fig. 6f and Extended Data Fig. 7d,e: direction counts, exact binomial
    for proto, dose, label in (("p2", "up1", "raising the gene's decoded expression by one nearest-neighbour distance"),
                               ("p1", "q99", "setting the gene's count to its 99th percentile and re-encoding")):
        for grp, gname in (("TF", "ten transcription factors"), ("marker", "seven marker-score genes")):
            for rnd in ("round2", "round0"):
                keys = ["perturbation", "protocols", proto, "summary", dose, grp, rnd]
                cell = get(V, keys)
                k, n = cell["k"], cell["n"]
                if abs(binom_p(k, n) - cell["binomial_p_one_sided"]) > 1e-15:
                    fail.append(f"perturbation {proto} {dose} {grp} {rnd}: binomial P differs")
                if proto == "p2":
                    printed = [("legends/edfig7.tex", 6, "$P = 0.011$" if grp == "TF" else "$P = 0.0078$")]
                    if rnd == "round2":
                        printed.insert(0, ("legends/fig6.tex", 7, "$P = 0.011$" if grp == "TF" else "$P = 0.0078$"))
                    panel = "Fig. 6f and Extended Data Fig. 7d" if rnd == "round2" else "Extended Data Fig. 7d"
                else:
                    printed = [("legends/edfig7.tex", 7, "$P = 9.8 \\times 10^{-4}$" if grp == "TF" else "$P = 0.0078$")]
                    panel = "Extended Data Fig. 7e"
                row(id=f"pert-{proto}-{grp}-{rnd}", panel=panel,
                    comparison=f"scCouple ({'round 2' if rnd == 'round2' else 'round 0'}): genes moving the predicted fate bias in the expected direction",
                    quantity=f"number of {gname} whose effect has the expected sign, {label}", unit="genes",
                    n=f"{n} genes (effects averaged over {V['perturbation']['protocols'][proto]['n_progenitors']} day-2 test progenitors and three seeds)",
                    resampling_unit="none", n_resamples="not applicable", test="exact binomial test (null probability 0.5)",
                    h1="more than half of the genes move the predicted fate bias in the expected direction", kind="binomial",
                    statistic_name="k of n", statistic=f"{k} of {n}", effect=k / n, ci=clopper_pearson(k, n),
                    ci_method="95% Clopper-Pearson interval of k / n", p_one_sided=cell["binomial_p_one_sided"], source=keypath(keys),
                    printed=printed, computed_here="Clopper-Pearson interval of k / n")

    # ---------------------------------------------------------------- O. comparisons whose 95% CI only the text gives (no P, no asterisk)
    for logical, name, key in DAY4:                                     # Results, day 4 (Extended Data Table 2)
        keys = ["fate_contrasts", "calibrated_ig_day4", key]
        cell = get(V, keys)
        z = z_from_p(cell["value"], cell["p_one_sided"])
        ig_check(4, r2, clones.row(logical), z, cell["value"])
        row(cat="ci_words", id=f"EDT2-calibrated_ig_day4-{logical}", panel="Extended Data Table 2 (day 4; stated in Results)",
            g1="scCouple (round 2)", g2=name, quantity="information gain, day 4", unit="nats per clonal relative",
            n="283 test clones", resampling_unit="test clones (paired)", n_resamples=2000, test=BOOT,
            kind="normal", dir=1, statistic_name="z = difference / bootstrap s.e.", statistic=z, effect=cell["value"], ci=cell["ci95"],
            ci_method="95% paired percentile bootstrap over test clones", p_reg=cell["p_one_sided"], source=keypath(keys),
            computed_here=FROM_P + "; P (two-sided) = 2Φ(−|z|)")
    keys = ["pretrained_start", "day6", "differences", "PT-r2 - PT-r0", "calibrated_ig"]   # Results: two rounds from the pretrained start
    cell = get(V, keys)
    z = z_from_p(cell["value"], cell["p_one_sided"])
    ig_check(6, "PT-r2", "PT-r0", z, cell["value"])
    row(cat="ci_words", id="F5b-pretrained_start-round2_minus_round0-day6", panel="Fig. 5b (stated in Results)",
        g1="scCouple (round 2, pretrained start)", g2="scCouple (round 0, pretrained start)", quantity="information gain, day 6",
        unit="nats per clonal relative", n="230 test clones", resampling_unit="test clones (paired)", n_resamples=2000, test=BOOT,
        kind="normal", dir=1,
        statistic_name="z = difference / bootstrap s.e.", statistic=z, effect=cell["value"], ci=cell["ci95"],
        ci_method="95% paired percentile bootstrap over test clones", p_reg=cell["p_one_sided"], source=keypath(keys),
        computed_here=FROM_P + "; P (two-sided) = 2Φ(−|z|)")
    cs = data.json(CS_REL)                                              # Results: CellTag-multi rounds (lambda = 0.3)
    for cid, vk, ck, a1, a2 in (("round1_minus_round0", "D1-C - L-e-C", "L0.3-r1 - L-e-C", "scCouple (round 1)", "scCouple (round 0)"),
                                ("round2_minus_round1", "D1-C-r2 - D1-C", "L0.3-r2 - L0.3-r1", "scCouple (round 2)", "scCouple (round 1)")):
        keys = ["celltag", "contrasts", vk]
        cell, c = get(V, keys), cs["score"]["contrasts"][ck]["cal"]
        if c["estimate"] != cell["value"] or c["ci95"] != cell["ci95"]:
            fail.append(f"CellTag {ck}: values.json differs from the score file")
        z = c["estimate"] / c["se"]
        if abs(2.0 * phi_sf(abs(z)) - c["p"]) > 1e-12 * max(1.0, c["p"]):
            fail.append(f"CellTag {ck}: 2 Phi(-|d/se|) differs from the stored two-sided P")
        row(cat="ci_words", id=f"F5f-celltag-{cid}", panel="Fig. 5f and Extended Data Fig. 6f (stated in Results)",
            g1=a1, g2=a2, qual=", CellTag-multi (lambda = 0.3)", quantity="information gain, day 21", unit="nats per clonal relative",
            n=f"{c['n_clones']} test clones", resampling_unit="test clones (paired)",
            n_resamples=V["methods_constants"]["statistics"]["clone_bootstrap_resamples"]["value"], test=BOOT, kind="normal", dir=1,
            statistic_name="z = difference / bootstrap s.e.", statistic=z, effect=cell["value"], ci=cell["ci95"],
            ci_method="95% paired percentile bootstrap over test clones", p_reg=c["p_one_sided_greater"], source=f'{CS_REL}: score.contrasts["{ck}"].cal',
            computed_here="z = difference / s.e., both at the source entry (the two-sided P there equals 2Φ(−|z|))",
            notes=f"the difference and interval are also in values.json at {keypath(keys)}")
    for b, bname in BENCH.items():                                      # Fig. 2e legend: 250 fine-tuning steps
        keys = ["finetune", "paired", "s2xe", "energy_distance", b, "250"]
        cell = get(V, keys)
        t, df, m, ci = paired_t(cell["per_seed"])
        if abs(m - cell["value"]) > 1e-12 or max(abs(x - y) for x, y in zip(ci, cell["ci95"])) > 1e-9:
            fail.append(f"Fig. 2e {b}: paired t interval differs from values.json")
        row(cat="ci_words", id=f"F2e-{b}", panel="Fig. 2e", g1="scCouple (pretrained)", g2="scCouple (from scratch)", qual=f", {bname}",
            quantity="energy distance to test cells after 250 fine-tuning steps", unit="energy distance (unitless)",
            n="3 seeds (seed k paired with seed k)", resampling_unit="none", n_resamples="not applicable", test="paired t-test over seeds",
            kind="t", dir=-1,
            statistic_name="t", statistic=t, df=df, effect=cell["value"], ci=cell["ci95"], ci_method="95% paired t interval (df 2)",
            source=keypath(keys), computed_here="t = mean / (s.d. / √3) over the three per-seed differences (per_seed at the source "
                                                "entry), df 2; P from the t distribution",
            notes=f"bracket on the figure: {cell['ratio']:.3g}-fold (scCouple (from scratch) over scCouple (pretrained), three-seed means)")
    eo, enc = V["encoder_objectives"]["fate"], data.json(ENC_REL)       # Extended Data Fig. 1c
    ed1c = []
    for grp in ("wot", "probe"):
        for st, blk in eo[grp].items():
            for k, cell in blk["minus_count_splitting"].items():
                if not (cell["ci95"][0] > 0 or cell["ci95"][1] < 0):
                    continue
                if grp == "wot" and st.startswith("weinreb"):
                    endpoint = enc["weinreb_wot"]["endpoints"][st.split("_")[1]]
                    fc, n_cl = endpoint["comparisons"][f"WOT ({k}) - WOT (s2xe)"]["calibrated_ig"], endpoint["n_clones"]
                    est_f = fc["difference"]
                elif grp == "wot":
                    fc = enc["celltag_wot"]["contrasts"][f"WOT-C ({k}) - WOT-C (s2xe)"]["cal"]
                    n_cl, est_f = fc["n_clones"], fc["estimate"]
                else:
                    day, pct = st.split("|")
                    fc = enc["probe"][day][f"{k}|{pct} - s2xe|{pct}"]
                    n_cl, est_f = fc["n_clones"], fc["estimate"]
                z = z_from_p(cell["value"], cell["p_one_sided"])
                if est_f != cell["value"] or abs(2.0 * phi_sf(abs(z)) - fc["p"]) > 1e-9 * fc["p"] or ("se" in fc and abs(z - est_f / fc["se"]) > 1e-9 * abs(z)):
                    fail.append(f"ED Fig. 1c {grp} {st} {k}: values.json differs from the released encoder file")
                setting = {"weinreb_day6": "day 6 (LARRY)", "weinreb_day4": "day 4 (LARRY)", "celltag_day21": "day 21 (CellTag-multi)"}.get(
                    st, f"{st.split('|')[0].replace('day', 'day ')} (LARRY)")
                on = ({"weinreb_day6": "WOT on LARRY, day 6", "weinreb_day4": "WOT on LARRY, day 4", "celltag_day21": "WOT on CellTag-multi, day 21"}[st]
                      if grp == "wot" else f"Lineage-supervised on LARRY, day {st.split('|')[0][-1]}, {st.split('|')[1]}% of clones")
                keys = ["encoder_objectives", "fate", grp, st, "minus_count_splitting", k]
                ed1c.append(row(cat="ci_words", id=f"ED1c-{grp}-{st.replace('|', '-')}-{k}", panel="Extended Data Fig. 1c",
                                g1=ENCODER[k], g2=ENCODER["s2xe"], qual=f", {on}",
                                quantity=f"information gain, {setting}", unit="nats per clonal relative", n=f"{n_cl} test clones",
                                resampling_unit="test clones (paired)", n_resamples=2000, test=BOOT,
                                kind="normal", dir=-1, statistic_name="z = difference / bootstrap s.e.", statistic=z, effect=cell["value"],
                                ci=cell["ci95"], ci_method="95% paired percentile bootstrap over test clones", p_reg=cell["p_one_sided"],
                                source=keypath(keys), computed_here=FROM_P + "; P (two-sided) = 2Φ(−|z|), equal to the two-sided P "
                                                                             f"of the released {ENC_REL.rsplit('/', 1)[1]}"))
    keys = ["perturbation", "protocols", "p2", "round2_minus_round0", "up1", "TF", "mean_signed_effect_difference"]   # ED Fig. 7e legend
    cell = get(V, keys)
    row(cat="ci_words", id="ED7e-TF-mean-shift", panel="Extended Data Fig. 7d", g1="scCouple (round 2)", g2="scCouple (round 0)",
        quantity="mean shift of the predicted neutrophil fate bias over the ten transcription factors, each signed by its expected "
                 "direction, raising the gene's decoded expression by one nearest-neighbour distance",
        unit="predicted neutrophil fate bias (fraction)",
        n=f"{V['perturbation']['protocols']['p2']['n_progenitors']} day-2 test progenitors (effects averaged over three seeds); ten genes",
        resampling_unit="progenitors (paired)", n_resamples=V["perturbation"]["protocols"]["p2"]["bootstrap"]["n"],
        test="paired progenitor bootstrap, normal approximation",
        kind="normal", dir=1, statistic_name="z = difference / bootstrap s.e.", statistic=cell["value"] / cell["se"], effect=cell["value"],
        ci=cell["ci95"], ci_method="95% paired percentile bootstrap over progenitors", p_reg=cell["p_one_sided"], source=keypath(keys),
        computed_here="z = difference / s.e., both at the source entry; P (two-sided) = 2Φ(−|z|)")

    # sentences that state a CI in words: attached to their rows; with the manuscript, each must be in the tex at its line and
    # its printed numbers must round from the row's
    words = []

    def printed_nums(s):
        return re.findall(r"-?\d+\.\d+", s.replace("$-$", "-").replace("−", "-"))

    def in_tex(f, ln, s):
        if tex is not None and s not in tex[f].splitlines()[ln - 1]:
            fail.append(f"text statement not at {f}:{ln}: {s[:60]}")

    def stmt(f, ln, s, ids, check, flip=False, kind="95% CI in words"):
        """Attach a sentence to rows and verify it. check: eff_lo_hi (last three numbers: difference, CI low, CI high),
        from_to_lo_hi (two levels, then the CI of their difference), above / below / includes (sign of the CI), none."""
        in_tex(f, ln, s)
        res = []
        for rid in ids:
            r = next(x for x in rows if x["id"] == rid)
            r["text"].append((f, ln, s))
            e, lo, hi = r["effect"], r["ci"][0], r["ci"][1]
            if flip:
                e, lo, hi = -e, -hi, -lo
            nums = printed_nums(s)
            ok = check(e, lo, hi, nums) if callable(check) else {"eff_lo_hi": lambda: all(sig_round(x, p) for x, p in zip((e, lo, hi), nums[-3:])),
                  "from_to_lo_hi": lambda: abs(e - (float(nums[1]) - float(nums[0]))) <= 1e-3 and all(sig_round(x, p) for x, p in zip((lo, hi), nums[2:4])),
                  "above": lambda: lo > 0, "below": lambda: hi < 0, "includes": lambda: lo <= 0 <= hi, "none": lambda: True}[check]()
            res.append(f"{rid}: {'consistent' if ok else 'DOES NOT MATCH'}")
            if not ok:
                mismatch.append(f"{f}:{ln} «{s}» vs {rid} (difference {r['effect']:.4f}, CI {r['ci'][0]:.4f} to {r['ci'][1]:.4f})")
        words.append(dict(where=f"{f}:{ln}", printed=s, number=", ".join(printed_nums(s)), kind=kind, rows=", ".join(ids), check="; ".join(res)))

    def no_row(f, ln, s, cells, check, kind="claim without an interval (no row)"):
        in_tex(f, ln, s)
        oks = []
        for kp, val, ci in cells:
            ok = check(val, ci)
            oks.append(f"{kp}: {val:+.4f} ({ci[0]:+.4f} to {ci[1]:+.4f}) {'consistent' if ok else 'DOES NOT MATCH'}")
            if not ok:
                mismatch.append(f"{f}:{ln} «{s}» vs {kp}")
        words.append(dict(where=f"{f}:{ln}", printed=s, number=", ".join(printed_nums(s)), kind=kind, rows="", check="; ".join(oks)))

    stmt("sections/results.tex", 38, "two rounds raised information gain from $-$0.011 to 0.133 nats per clonal relative (95\\% "
         "confidence interval (CI) on the gain, 0.082 to 0.201", ["F4a-calibrated_ig-L-e"], "from_to_lo_hi")
    stmt("sections/results.tex", 40, "95\\% CI above zero for all except PRESCIENT",
         ["F4a-calibrated_ig-OT-CFM", "F4a-calibrated_ig-PI-SDE", "F4a-calibrated_ig-scDiffEq"], "above")
    stmt("sections/results.tex", 40, "95\\% CI above zero for all except PRESCIENT", ["F4a-calibrated_ig-PRESCIENT"], "includes")
    stmt("sections/results.tex", 40, "the CoSpar map", ["F4a-calibrated_ig-CoSpar-SPD"], "above")
    stmt("legends/fig4.tex", 3, "PRESCIENT's 95\\% CI includes zero", ["F4a-calibrated_ig-PRESCIENT"], "includes")
    stmt("sections/results.tex", 40, "At day 4, round 2's lead over every snapshot baseline and CoSpar had a "
         "paired 95\\% CI above zero", [f"EDT2-calibrated_ig_day4-{lg}" for lg, _, _ in DAY4], "above")
    stmt("sections/results.tex", 48, "Two rounds of self-coupling still raised day-6 information gain by 0.080 (95\\% CI 0.029 to 0.132)",
         ["F5b-pretrained_start-round2_minus_round0-day6"], "eff_lo_hi")
    stmt("sections/results.tex", 54, "One round raised information gain by 0.060 (95\\% CI 0.012 to 0.107)", ["F5f-celltag-round1_minus_round0"], "eff_lo_hi")
    stmt("sections/results.tex", 54, "a second did not improve further ($-$0.027; 95\\% CI $-$0.053 to 0.002)", ["F5f-celltag-round2_minus_round1"], "eff_lo_hi")
    stmt("legends/fig2.tex", 7, "where pretrained is lower on each time course (95\\% confidence interval excludes zero)",
         [f"F2e-{b}" for b in BENCH], "below")
    n_all = sum(len(blk["minus_count_splitting"]) for grp in ("wot", "probe") for blk in eo[grp].values())
    n_fav = sum(r["effect"] < 0 for r in ed1c)
    stmt("legends/edfig1.tex", 5, "seven of the eight that exclude zero favour count splitting", [r["id"] for r in ed1c], "none")
    words[-1]["check"] = (f"{len(ed1c)} of {n_all} differences exclude zero, {n_fav} negative (favour count splitting): "
                          + ("consistent" if (len(ed1c), n_fav) == (8, 7) else "DOES NOT MATCH"))
    if (len(ed1c), n_fav) != (8, 7):
        mismatch.append(f"legends/edfig1.tex:5: {len(ed1c)} differences exclude zero, {n_fav} favour count splitting")
    stmt("legends/edfig7.tex", 6, "round 2 enlarged the ten factors' mean shift over round 0 by 0.016 (95\\% progenitor-bootstrap CI 0.011 to 0.021)",
         ["ED7e-TF-mean-shift"], "eff_lo_hi")
    for s, rid, flip in (("lowered the correlation by 0.116 (95\\% CI 0.022 to 0.208)", "ED7d-7-r", True),
                         ("Nearest-neighbour targets lowered the correlation by 0.055 (0.012 to 0.098)", "ED7d-3-r", True),
                         ("raised the AUC by 0.039 (0.013 to 0.068)", "ED7d-6-auc", False),
                         ("the correlation by 0.025 (0.006 to 0.047)", "ED7d-6-r", False),
                         ("the AUC rose by 0.053 (0.019 to 0.088)", "ED7d-5-auc", False),
                         ("the correlation by 0.050 (0.018 to 0.086)", "ED7d-5-r", False),
                         ("raised the correlation by 0.077 (0.006 to 0.151)", "ED7d-8-r", False)):
        stmt("sections/si_notes.tex", 48, s, [rid], "eff_lo_hi", flip=flip)
    stmt("sections/si_notes.tex", 48, "the information gain by 0.048 ($-$0.005 to 0.101; one-sided $P=0.040$)", ["ED7d-7-ig"],
         lambda e, lo, hi, nums: all(sig_round(x, q) for x, q in zip((e, lo, hi), nums[:3])), flip=True)
    stmt("sections/si_notes.tex", 48, "The other four changes moved the information gain by at most 0.016, with paired 95\\% CIs that include zero",
         [f"ED7d-{i}-ig" for i in (3, 5, 6, 8)], lambda e, lo, hi, nums: lo <= 0 <= hi and round(abs(e), 3) <= 0.016)
    # claims that name no interval: no row; listed with what the stored intervals say
    ab8 = [(f"ablation[8].{k}", AB[8][k]["value"], AB[8][k]["ci95"]) for k in ("delta", "auroc_minus_round1")]
    no_row("sections/si_notes.tex", 48, "did not detectably change the information gain or AUC", ab8, lambda v, ci: ci[0] <= 0 <= ci[1])
    cg = V["clone_group_gain"]["by_relatives"]
    no_row("sections/results.tex", 64, "clones with neutrophil relatives (alone or alongside monocytes) showed little change in information gain",
           [(f'clone_group_gain.by_relatives["{g}"].gain', cg[g]["gain"]["value"], cg[g]["gain"]["ci95"]) for g in ("Neu only", "both Neu and Mo")],
           lambda v, ci: ci[0] <= 0 <= ci[1])
    for f, ln, s_ in (("sections/results.tex", 24, "scCouple approached the best fully trained published model on LARRY"),
                      ("sections/results.tex", 38, "matched the best one at day 6"),
                      ("sections/results.tex", 40, "It also matched non-generative WOT (default)"),
                      ("sections/results.tex", 42, "round 2 likewise outperformed round 0 and every snapshot baseline and matched WOT"),
                      ("sections/results.tex", 42, "matched or surpassed non-generative WOT")):
        no_row(f, ln, s_, [], lambda v, ci: True)
        words[-1]["check"] = "no interval stated"
    for f, ln, s in (("legends/edfig3.tex", 5, "horizontal lines show paired $t$ 95\\% confidence intervals over three seeds"),
                     ("legends/edfig4.tex", 2, "vertical lines show paired $t$ 95\\% confidence intervals"),
                     ("legends/edfig6.tex", 10, "95\\% CIs over 200 clone-bootstrap resamples")):
        in_tex(f, ln, s)
        words.append(dict(where=f"{f}:{ln}", printed=s, number="", kind="intervals drawn, no claim of a difference (no row)", rows="", check="no test stated"))
    for r in rows:
        if r["cat"] == "ci_words" and not r["text"]:
            fail.append(f"{r['id']}: a comparison kept for a CI in words, but no sentence names it")
        if r["stars"] and not (r["ci"][0] > 0 or r["ci"][1] < 0):
            fail.append(f"{r['id']}: starred, but the CI includes zero")

    # ================================================================ manuscript checks (with --manuscript)
    def printed_side(r):
        return r["p_adjusted"] if isinstance(r["p_adjusted"], float) else r["p_one_sided"]

    n_of = Counter((f, ln, tok) for r in rows for f, ln, tok in r["printed"])
    coverage, toks, stars = [], [], {}
    if tex is not None:
        toks = tex_p_tokens(tex)
        assigned = {}
        for r in rows:
            for f, ln, tok in r["printed"]:
                assigned.setdefault((f, ln, tok), []).append(r["id"])
        seen = set()
        for f, ln, tok, numb, kind in toks:
            key = next((k for k in assigned if k[0] == f and k[1] == ln and (k[2] == tok or tex_number(k[2]) == numb)), None)
            ids = assigned.get(key, []) if key else []
            if key:
                seen.add(key)
            members = [r for r in rows if r["id"] in ids]
            if not members:
                coverage.append(dict(where=f"{f}:{ln}", printed=tok, number=numb, kind=kind, rows="", check="NOT ASSIGNED"))
                fail.append(f"printed P {f}:{ln} {tok} has no row")
                continue
            if any(not isinstance(printed_side(r), float) for r in members):
                fail.append(f"printed P {f}:{ln} {tok}: a row has no P on the printed side")
                continue
            if kind == "bound":
                mx = max(printed_side(r) for r in members)
                ok = mx <= float(numb) and (sig_round(mx, numb) or ceil_round(mx, numb))
                chk = f"max of {len(members)} = {mx:.6g}; " + (("equals the bound when rounded" if sig_round(mx, numb) else
                                                                 "equals the bound when rounded up") if ok else "DOES NOT MATCH the bound")
            else:
                bad = [r["id"] for r in members if not sig_round(printed_side(r), numb)]
                ok = not bad
                chk = "each rounds to the printed value" if ok else f"DOES NOT MATCH: {bad}"
            if not ok:
                mismatch.append(f"{f}:{ln} {tok}: {chk}")
            coverage.append(dict(where=f"{f}:{ln}", printed=tok, number=numb, kind=kind, rows=", ".join(ids), check=chk))
        for k in assigned:
            if k not in seen:
                fail.append(f"assigned printed P {k} not found in the tex")
        stars = page_stars(pages)
        for p, lst in stars.items():
            want, got = Counter(lst), Counter(tok for r in rows for pg, tok in r["stars"] if pg == p)
            if want != got:
                fail.append(f"asterisks on {p}: page {sorted((want - got).elements())} not in rows; rows {sorted((got - want).elements())} not on the page")
            for tok, c in want.items():
                coverage.append(dict(where=p, printed=tok, number=tok.rstrip("*"), kind=f"asterisk x{c}",
                                     rows=", ".join(r["id"] for r in rows if (p, tok) in r["stars"]), check="assigned" if got[tok] == c else "MISMATCH"))
        for r in rows:
            for pg, tok in r["stars"]:
                if pg not in stars:
                    fail.append(f"{r['id']}: asterisk {tok} expected on {pg}, page has none")

    # notes the reader needs: an asterisk against a two-sided P at or above 0.05; a difference opposite to the fixed direction
    notes_out = []
    for r in rows:
        extra = []
        if ((r["stars"] or r["text"]) and (r["ci"][0] > 0 or r["ci"][1] < 0) and isinstance(r["p_two_sided"], float)
                and r["p_two_sided"] >= 0.05):
            extra.append(f"the two-sided normal-approximation P is {r['p_two_sided']:.2g} while the 95% percentile CI excludes zero; "
                         "the asterisk follows the interval")
            notes_out.append(f"{r['id']}: 95% CI excludes zero, two-sided normal P = {r['p_two_sided']:.4f}")
        if isinstance(r["p_one_sided"], float) and r["p_one_sided"] > 0.5:
            extra.append("the difference lies on the other side of the direction fixed in advance, so the one-sided P is above 0.5")
        r["notes"] = "; ".join(x for x in [r["notes"]] + extra if x)

    # ================================================================ write
    args.out.mkdir(parents=True, exist_ok=True)

    def fmt(x):
        if isinstance(x, float):
            return repr(x)
        return "" if x is None else str(x)

    rid_check = {}
    if tex is not None:
        for c in coverage:
            for rid in [x.strip() for x in c["rows"].split(",") if x.strip()]:
                rid_check.setdefault(rid, []).append(f"{c['where']} {c['printed']}: {c['check']}")
        for c in words:
            for rid in [x.strip() for x in c["rows"].split(",") if x.strip()]:
                rid_check.setdefault(rid, []).append(f"{c['where']} (CI in words): {c['check'].split(rid + ': ')[-1].split(';')[0]}")
    table = []
    for r in rows:
        loc = ([f"{fl}:{ln} {tok}" for fl, ln, tok in r["printed"]] + [f"figures/{pg}.pdf: {tok}" for pg, tok in r["stars"]]
               + [f"{fl}:{ln} «{s}» (95% CI in words)" for fl, ln, s in r["text"]])
        how = " + ".join(x for x, on in (("P printed", r["printed"]), ("asterisk", r["stars"]), ("95% CI in words", r["text"])) if on) or "unprinted supplementary test"
        side = "two-sided, Holm-adjusted (p_adjusted)" if isinstance(r["p_adjusted"], float) else "one-sided (p_one_sided)"
        printed_p = " | ".join(f"{tok} at {fl}:{ln}, {side}" + (f", bound over {n_of[(fl, ln, tok)]} tests" if "leq" in tok else "")
                               for fl, ln, tok in r["printed"])
        ast = ""
        if r["stars"]:
            ast = ("95% paired t interval excludes zero" if r["kind"] == "t" else
                   "95% paired percentile bootstrap CI excludes zero; the asterisk follows this interval and can differ from the "
                   "normal-approximation P at the boundary")
        table.append([fmt(x) for x in (r["id"], how, " | ".join(loc), r["panel"], r["comparison"], r["quantity"], r["unit"], r["n"],
                                       r["resampling_unit"], r["n_resamples"], r["test"], r["h1"], r["statistic_name"], r["statistic"],
                                       r["df"], r["effect"], r["ci"][0], r["ci"][1], r["ci_method"], ast, r["p_one_sided"],
                                       r["p_two_sided"], r["p_adjusted"], r["adjustment"], printed_p, "; ".join(rid_check.get(r["id"], [])),
                                       r["source"], r["computed_here"], r["notes"])])
    with (args.out / "tests.tsv").open("w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(COLS)
        w.writerows(table)
    if tex is not None:
        with (args.out / "coverage.tsv").open("w", newline="") as f:
            w = csv.writer(f, delimiter="\t", lineterminator="\n")
            w.writerow(["where", "printed", "number", "kind", "rows", "check"])
            for c in coverage + words:
                w.writerow([c[k] for k in ("where", "printed", "number", "kind", "rows", "check")])

    # the given list: every row and column equal (numbers to 1e-12 relative)
    if args.check:
        given = {r["test_id"]: r for r in csv.DictReader(args.check.open(newline=""), delimiter="\t")}
        mine = {t[0]: dict(zip(COLS, t)) for t in table}
        if set(given) != set(mine):
            fail.append(f"--check: test ids differ ({sorted(set(given) ^ set(mine))[:5]})")
        for tid in sorted(set(given) & set(mine)):
            for c in COLS:
                if c == "printed_check" and tex is None:
                    continue
                a, b = given[tid].get(c, ""), mine[tid][c]
                if c in NUMERIC:
                    try:
                        same = a == b or math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=0.0)
                    except ValueError:
                        same = False
                else:
                    same = a == b
                if not same:
                    fail.append(f"--check: {tid} {c}: given {a[:40]!r}, computed {b[:40]!r}")
    reported = Counter(t[1] for t in table)
    out = {"utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "manuscript": f"{args.manuscript.name} at {args.commit}" if tex is not None else "not read",
           "inputs": {"data": data.read, "code": "experiments.fate.clone_fate_metrics"},
           "rows": len(rows), "reported_as": dict(reported), "printed_p_tokens": len(toks), "asterisks": sum(len(v) for v in stars.values()),
           "ci_in_words_statements": len(words), "compared_with": str(args.check) if args.check else None,
           "gate": {"pass": not fail, "failures": fail}, "manuscript_mismatches": mismatch, "notes": notes_out}
    (args.out / "check.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    if fail:
        raise SystemExit("gate failed:\n" + "\n".join(fail[:40]))
    print(f"gate pass: {len(rows)} rows ({dict(reported)})" + (f", {len(toks)} printed P tokens, {out['asterisks']} asterisks" if tex is not None else "")
          + (f"; equal to {args.check}" if args.check else ""))
    for x in mismatch:
        print("  manuscript mismatch:", x)
    for x in notes_out:
        print("  note:", x)


if __name__ == "__main__":
    main()
