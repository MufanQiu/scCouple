"""Replay: draw a figure or table of the paper from the public inputs, step by step, and compare it with the published page.

An item of the paper (a figure, an Extended Data figure or table, a supplementary table) is a chain of steps: exports write
the data tables, panel scripts draw the panels, a page script puts them on a page, and some items then have changes made on
that page (a panel replaced or appended, a label edited). figures/replay/items/<key>.json lists the chain of each item:

    {"item": "Extended Data Fig. 4", "page": "edfig4.pdf", "output": "out/edR/page/ed4_page_v3_aligned_v2.pdf",
     "steps": [{"script": "edR/panel_ed4_b_v1.R", "args": [], "env": {"B_W": "180"}, "kind": "panel", "panel": "b"}, ...],
     "pixel_note": ..., "gate_note": ...}

    kind   copy | export | gate | panel | page | page_export | in_place
           copy: replay/copy_inputs.py puts an input where an export expects a copy of it; in_place: a change made on the
           page of an earlier step
    base   for in_place steps: the page the step changes, a file under the run's root written by an earlier step; the
           script gets it as CW_BASE_PAGE
    panel  for a step that draws a panel: its letter on the page (null, with "replaced_by", when a later step replaced it)

Inputs. CW_REPO (or --repo; default: the dataset repository's figures/ folder, paths.data('figures')) holds values.json,
root/ (the data and exploration tables the exports read) and results/ (result files of the experiments). They are
downloaded with `python scripts/download.py --pattern 'figures/*'`.

A run uses a run folder (--work; default paths.work('figures')), made new unless --keep is given:
    root/     data, explore (copies of CW_REPO/root), scripts (figures/code), out
    repo/     values.json, results/ (copies) and root (a link to the run's root/)
Every step runs in a clean environment with the run's root as its working folder: CW_FIG_ROOT = <run>/root,
CW_REPO = <run>/repo, CW_PYTHON, CW_RSCRIPT, CW_TECTONIC, FIG_FT=6 and a UTF-8 locale; CHROMIUM, CW_FONT_DIR, ARIAL,
ARIAL_BOLD, CW_XELATEX and TECTONIC_CACHE_DIR are handed on when set. The scripts never overwrite a file, so a step that
two items share runs once per run folder.

Every file a step reads is recorded: before a step the access time of every file under root/ and repo/ is set to a date
older than its modification time, so the file system moves it on the first read (this needs a file system that updates
access times, as relatime and strictatime mounts do; on a noatime mount no read is recorded). A result lists, for each
step and for the item, the inputs read (under their names in CW_REPO, with the SHA-256 of the bytes read), the code read
and the files of earlier steps it read.

Fonts. Steps that change a page in place subset the fonts they add with PyMuPDF. In PyMuPDF 1.28.0 MuPDF's own subsetter can
break the fonts a page already embeds, depending on the memory allocator: on macOS it works with MallocNanoZone=0, which the
tool therefore sets for every step (the variable means nothing elsewhere); 1.28.2 has no such dependence.

The model's name has two layers. The scripts, the input tables and values.json name the model by its identifier, Chreode:
rows are matched with it, values are looked up with it, random draws are seeded with tags that hold it and gates compare it.
What a page prints is the display name, one parameter: --model-name (default scCouple, the name the paper prints;
--model-name Chreode prints the identifier). The tool hands it to every step as CW_MODEL_NAME and changes no file:
code/common/display_name.R and code/common/display_name.py map a label when it is measured, drawn or looked up on a page,
and text read from a page back to the identifier, so layouts are computed for the name that is shown. The comparison with
a reference page reads the display name on both pages as the identifier, so a reference that prints either name can be
compared, and it reports the words of the new page that still hold the identifier (none when another name is shown).

With --reference <folder> the item's output is compared with <folder>/<page> (the published page):
    1 page size   2 embedded fonts   3 text layer (the words, in order)   4 printed numbers
    5 the gate tables the steps wrote (the scripts compare every drawn and printed value with values.json and stop when one
      differs; rows that failed without stopping a script are listed, and the item's "gate_note" says what they are)
    6 pixels at 300 dpi that differ (recorded; the item's "pixel_note" says where they are and why)
Checks 1 to 5 decide whether the replay drew the same page. Check 6 is a reference only: the count holds for the rendering it was
made with (MuPDF through PyMuPDF, 300 dpi, DeviceRGB without alpha, anti-aliased; the result names the versions) and another
renderer or version gives another count, also where this one finds none: the replayed file and the reference are written by
different runs of the tools, so their marks can differ by thousandths of a point and their content streams in how a move is written.
--record writes the result to figures/replay/results/<key>.json.

    python figures/replay/replay.py --list
    python figures/replay/replay.py --manifest [<key> ...]   writes replay/manifest.json from the item files and the recorded results
    python figures/replay/replay.py <key> [<key> ...] [--work <folder>] [--repo <folder>] [--keep] [--model-name <name>]
                     [--reference <folder> [--reference-name <name>]] [--record] [--compare-only]
                     [--rscript <Rscript>] [--python <python>] [--tectonic <tectonic>]
                     [--upto <N> --output <file under the root>]     a page of the chain against the reference of that stage
    --compare-only: no step runs; the pages of a finished replay in the run folder are compared with the reference again.

Needs PyMuPDF and numpy for the comparison.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

FIGS = Path(__file__).resolve().parents[1]                # figures/ of the code repository
CODE = FIGS / "code"
REPLAY = FIGS / "replay"
try:
    from experiments.common import paths
except ImportError:                                       # run as a script from a checkout: the repository root is above figures/
    sys.path.insert(0, str(FIGS.parent))
    from experiments.common import paths

MM = 72 / 25.4
NUM = re.compile(r"^[−+-]?\d[\d,]*(\.\d+)?%?\*?$")
NAME = "Chreode"                                          # the model's identifier: the name the code and the inputs are written with
SHOWN = "scCouple"                                        # the name the paper's pages print, the default display name
OTHER_TOOLS = ("CHROMIUM", "CW_FONT_DIR", "ARIAL", "ARIAL_BOLD", "CW_XELATEX", "TECTONIC_CACHE_DIR")   # handed to the steps when set:
#   a headless Chromium (Fig. 1), the Arial files, XeLaTeX, tectonic's cache (the tables compile from the cache only)
UNREAD_NS = 946_684_800 * 10**9                           # 1 January 2000, the access time that marks a file as not read


def items() -> dict:
    return {p.stem: json.loads(p.read_text()) for p in sorted((REPLAY / "items").glob("*.json"))}


def held_back() -> dict:
    """Inputs of the manifest that are not published (Fig. 1's drawing), with the reason."""
    m = REPLAY / "manifest.json"
    return json.loads(m.read_text()).get("held_back", {}) if m.exists() else {}


def staged_code() -> dict[str, bytes]:
    """The code tree as it is shipped: {path under figures/code: bytes}. The paths of the authors' machines were replaced
    by the environment variables when the code was exported, so nothing is rewritten here."""
    return {p.relative_to(CODE).as_posix(): p.read_bytes() for p in sorted(CODE.rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts}


def check_repo(repo: Path) -> None:
    missing = [x for x in ("values.json", "root", "results") if not (repo / x).exists()]
    if missing:
        sys.exit(f"{repo} lacks {missing}: download the inputs (python scripts/download.py --pattern 'figures/*') "
                 "and set CW_REPO or --repo to the local copy of the dataset repository's figures/ folder")


def setup(work: Path, repo_in: Path, name: str = SHOWN) -> dict:
    root, repo = work / "root", work / "repo"
    if work.exists():
        if any(work.iterdir()) and not (work / "setup.json").exists():
            sys.exit(f"{work} is not empty and is not a run folder of this tool; give another --work")
        shutil.rmtree(work)
    for d in (root, repo, work / "home", work / "logs"):
        d.mkdir(parents=True)
    for sub in sorted(p.name for p in (repo_in / "root").iterdir() if p.is_dir()):
        shutil.copytree(repo_in / "root" / sub, root / sub)
    shutil.copy2(repo_in / "values.json", repo / "values.json")
    shutil.copytree(repo_in / "results", repo / "results")
    sc_src = (repo_in / "supplementary_checks") if (repo_in / "supplementary_checks").is_dir() else (repo_in.parent / "supplementary_checks")
    if sc_src.is_dir():
        shutil.copytree(sc_src, repo / "supplementary_checks")
    (repo / "root").symlink_to(root)                                              # some copy steps read the root's inputs from CW_REPO/root
    files = staged_code()
    for rel, b in files.items():
        p = root / "scripts" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b)
    for d in sorted({rel.split("/")[0] for rel in files if "/" in rel}):           # the scripts write into out/<folder>/{panels,page} and do not make them
        for sub in ("panels", "page"):
            (root / "out" / d / sub).mkdir(parents=True, exist_ok=True)
        (root / "data" / d).mkdir(parents=True, exist_ok=True)                    # nor data/<folder>
    given = sorted(p.relative_to(work).as_posix() for p in files_of(work) if "scripts" not in p.relative_to(work).parts[:2])
    sha = {in_repository(rel): hashlib.sha256((work / rel).read_bytes()).hexdigest() for rel in given}     # as CW_REPO holds them
    (work / "inputs.json").write_text(json.dumps({"given": given, "copies": {}, "sha256": sha}, indent=0))
    return {"scripts": len(files), "repo": str(repo_in), "inputs": len(given), "model_name": name}


def check_name(name: str) -> None:
    """A display name: letters, digits, spaces, '.', '+' and '-', and either the identifier itself or a name that does
    not contain it (the comparison reads the display name back as the identifier)."""
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9 .+-]*", name) or (name != NAME and NAME.lower() in name.lower()):
        sys.exit(f"--model-name {name!r}: letters, digits, spaces, '.', '+' and '-' only, and {NAME} itself or a name that "
                 f"does not contain it")


def files_of(work: Path) -> list[Path]:
    """The files a step can read: the root and the repository copy (links are not followed)."""
    return [Path(dp) / f for top in (work / "root", work / "repo") for dp, _, fn in os.walk(top) for f in fn
            if not (Path(dp) / f).is_symlink() and "__pycache__" not in Path(dp).parts]


def known_inputs(work: Path) -> dict:
    f = work / "inputs.json"
    return json.loads(f.read_text()) if f.exists() else {"given": [], "copies": {}}


def in_repository(rel: str) -> str:
    """A file of the run folder under its name in CW_REPO (values.json, root/..., results/...)."""
    return rel.removeprefix("repo/")


def input_hashes(work: Path, names: list[str]) -> dict[str, str | None]:
    """The SHA-256 of each input read (named as in CW_REPO), of the bytes CW_REPO holds: taken when the run folder was set
    up."""
    kept = known_inputs(work).get("sha256", {})
    if all(n in kept for n in names):
        return {n: kept[n] for n in names}
    out = {}
    for n in names:                                                              # a run folder set up before the hashes were kept
        p = work / n if n.startswith("root/") else work / "repo" / n
        out[n] = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
    return out


def mark_unread(files: list[Path]) -> None:
    for p in files:
        os.utime(p, ns=(UNREAD_NS, p.stat().st_mtime_ns))


def files_read(work: Path, files: list[Path], written: set[str]) -> dict:
    """Of the files marked before a step, those the step read: inputs under their name in CW_REPO, code under scripts/,
    and files that earlier steps wrote (the data tables a panel draws, the panels a page takes), under the root."""
    known = known_inputs(work)
    given, copies = set(known["given"]), known["copies"]
    inputs, code, earlier = set(), set(), set()
    for p in files:
        rel = p.relative_to(work).as_posix()
        if not p.exists() or p.stat().st_atime_ns == UNREAD_NS or rel.removeprefix("root/") in written:
            continue
        if rel.startswith("root/scripts/"):
            code.add(rel.removeprefix("root/scripts/"))
        elif rel in given or rel in copies:
            inputs.add(in_repository(copies.get(rel, rel)))
        else:
            earlier.add(rel.removeprefix("root/"))
    return {"inputs": sorted(inputs), "code": sorted(code), "from_earlier_steps": sorted(earlier)}


def tree(root: Path) -> dict[str, float]:
    return {p.relative_to(root).as_posix(): p.stat().st_mtime for d in ("out", "data", "tables") if (root / d).exists() for p in (root / d).rglob("*") if p.is_file()}


def run_step(work: Path, step: dict, tools: dict, name: str = SHOWN) -> dict:
    root = work / "root"
    rel, args, env = step["script"], step.get("args", []), dict(step.get("env", {}))
    if step.get("base"):
        if not (root / step["base"]).is_file():
            return {**step, "exit": 1, "seconds": 0.0, "tail": [f"the base page {step['base']} is not there"], "wrote": []}
        env["CW_BASE_PAGE"] = str(root / step["base"])
    cmd = [tools["rscript"] if rel.endswith(".R") else tools["python"], f"scripts/{rel}", *args]
    full = {"PATH": os.pathsep.join([str(Path(tools["python"]).parent), "/usr/bin", "/bin"]), "HOME": str(work / "home"), "TMPDIR": str(work / "home"),
            "MPLCONFIGDIR": str(work / "home" / "mpl"), "CW_FIG_ROOT": str(root), "CW_REPO": str(work / "repo"), "CW_PYTHON": tools["python"],
            "CW_TECTONIC": tools["tectonic"], "CW_RSCRIPT": tools["rscript"], "LANG": "en_US.UTF-8", "LC_ALL": "en_US.UTF-8", "FIG_FT": "6",
            "PYTHONDONTWRITEBYTECODE": "1",                                      # no __pycache__ among the staged scripts
            "MallocNanoZone": "0",                                               # macOS: see "Fonts" in the file's docstring
            "CW_MODEL_NAME": name,                                               # the display name; the identifier stays in code and data
            **{k: os.environ[k] for k in OTHER_TOOLS if os.environ.get(k)}, **env}
    before, marked = tree(root), files_of(work)
    mark_unread(marked)
    t = time.time()
    r = subprocess.run(cmd, cwd=root, env=full, capture_output=True, text=True)
    after = tree(root)
    wrote = sorted(k for k, m in after.items() if before.get(k) != m)
    read = files_read(work, marked, set(wrote))
    (work / "logs" / (re.sub(r"[^A-Za-z0-9_.-]+", "__", " ".join([rel, *args, *sorted(env)])) + ".log")).write_text(r.stdout + "\n--- stderr ---\n" + r.stderr)
    tail = [ln for ln in (r.stdout + r.stderr).splitlines() if ln.strip()][-8:]
    return {**step, "exit": r.returncode, "seconds": round(time.time() - t, 1), "tail": tail if r.returncode else [],
            "wrote": wrote, "read": read}


def gate_tables(root: Path, written: list[str]) -> dict:
    """The check and gate tables among the written files: their rows, and the rows whose verdict is a failure. The verdict is the
    column named pass, result or ok (the last column when none is named so): the tables' other columns hold what was got and
    wanted, which may themselves be FALSE."""
    files = rows = failed = 0
    bad = []
    for rel in written:
        if not re.search(r"(check|gate)", Path(rel).name, re.I) or not rel.endswith(".csv"):
            continue
        table = list(csv.reader(open(root / rel, newline="", encoding="utf-8", errors="replace")))
        if not table:
            continue
        files += 1
        head = [h.strip().lower() for h in table[0]]
        col = next((head.index(h) for h in ("pass", "result", "ok", "passed") if h in head), len(head) - 1)
        for r in table[1:]:
            rows += 1
            if col < len(r) and r[col].strip().lower() in ("fail", "false", "failed"):
                failed += 1
                bad.append(f"{rel}: {' | '.join(r)[:200]}")
    return {"tables": files, "rows": rows, "failed": failed, "failed_rows": bad[:20]}


def compare(new_pdf: Path, ref_pdf: Path, name: str = SHOWN) -> dict:
    import fitz
    import numpy as np

    a, b = fitz.open(ref_pdf)[0], fitz.open(new_pdf)[0]
    size = lambda p: [round(p.rect.width / MM, 2), round(p.rect.height / MM, 2)]                     # noqa: E731
    fonts = lambda p: sorted({f[3].split("+")[-1] + " (" + f[2] + ")" for f in p.get_fonts()})       # noqa: E731
    as_code = lambda p: " ".join(w[4] for w in p.get_text("words")).replace(name, NAME).split(" ")   # noqa: E731  both pages read with the identifier
    wa, wb = as_code(a), as_code(b)
    ca, cb = collections.Counter(wa), collections.Counter(wb)
    na, nb = collections.Counter(w for w in wa if NUM.match(w)), collections.Counter(w for w in wb if NUM.match(w))
    out = {"page_mm": {"reference": size(a), "new": size(b), "same": size(a) == size(b)},
           "fonts": {"reference": fonts(a), "new": fonts(b), "same": fonts(a) == fonts(b)},
           "words": {"reference": len(wa), "new": len(wb), "same_in_order": wa == wb, "same_with_counts": ca == cb,
                     "only_reference": dict((ca - cb).most_common(15)), "only_new": dict((cb - ca).most_common(15))},
           "numbers": {"reference": sum(na.values()), "new": sum(nb.values()), "same": na == nb, "only_reference": dict(na - nb), "only_new": dict(nb - na)}}

    def ras(p):
        pm = p.get_pixmap(dpi=300, alpha=False)
        return np.frombuffer(pm.samples, np.uint8).reshape(pm.height, pm.width, 3).astype(np.int16)

    A, B = ras(a), ras(b)
    if A.shape == B.shape:
        d = np.abs(A - B).max(axis=2)
        px = {"total": int(d.size), "differing": int((d > 0).sum()), "percent": round(100 * float((d > 0).mean()), 4),
              "differing_by_more_than_8_levels": int((d > 8).sum()), "largest_level_difference": int(d.max())}
        if (d > 8).any():
            ys, xs = np.nonzero(d > 8)
            k = 300 / 25.4
            px["box_mm_of_those"] = [round(float(v), 1) for v in (xs.min() / k, ys.min() / k, (xs.max() + 1) / k, (ys.max() + 1) / k)]
    else:
        px = {"compared": False, "reference_px": list(A.shape[:2]), "new_px": list(B.shape[:2])}
    aa = fitz.TOOLS.show_aa_level()                                                 # a pixel count holds for this rendering only
    px["rendering"] = {"renderer": f"MuPDF {fitz.VersionFitz} (PyMuPDF {fitz.VersionBind})", "dpi": 300, "colourspace": "DeviceRGB, no alpha",
                       "antialiasing_levels": {"graphics": aa["graphics"], "text": aa["text"]}}
    out["pixels_300dpi"] = px
    if name != NAME:
        left = [w[4] for w in b.get_text("words") if NAME in w[4]]
        out["display_name"] = {"shown": name, "on_the_page": sum(name in w[4] for w in b.get_text("words")),
                               "identifier_left_on_the_page": left}
    return out


def run_item(key: str, item: dict, work: Path, tools: dict, reference: Path | None, upto: int | None = None, output: str | None = None,
             name: str = SHOWN) -> dict:
    """Replays the item. `upto` runs only its first steps and `output` names the file to compare (to check a page of the chain
    against the page of that stage)."""
    item = {**item, "steps": item["steps"][:upto] if upto else item["steps"], "output": output or item["output"]}
    root, done_file = work / "root", work / "done.json"
    for src, dst in item.get("copies", []):
        if not (root / dst).exists():
            (root / dst).parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(root / src, root / dst) if (root / src).is_dir() else shutil.copy2(root / src, root / dst)
            known = known_inputs(work)                                            # a read of the copy is a read of the input it copies
            pairs = [(p, root / src / p.relative_to(root / dst)) for p in (root / dst).rglob("*") if p.is_file()] if (root / dst).is_dir() else [(root / dst, root / src)]
            for d, s in pairs:
                rel = s.relative_to(work).as_posix()
                if rel in known["given"] or rel in known["copies"]:
                    known["copies"][d.relative_to(work).as_posix()] = known["copies"].get(rel, rel)
            (work / "inputs.json").write_text(json.dumps(known, indent=0))
    steps, ok = [], True
    for step in item["steps"]:
        ident = json.dumps([step["script"], step.get("args", []), step.get("env", {}), step.get("base")], sort_keys=True)
        done = json.loads(done_file.read_text()) if done_file.exists() else {}
        if ident in done:                                                   # shared with an item drawn before in this folder
            was = done[ident] if isinstance(done[ident], dict) else {"wrote": done[ident]}
            steps.append({**step, "exit": 0, "seconds": 0.0, "ran_for_an_earlier_item": True, **was})
            print(f"[{key}] done {step['script']}")
            continue
        s = run_step(work, step, tools, name)
        steps.append(s)
        print(f"[{key}] {'ok  ' if s['exit'] == 0 else 'FAIL'} {step['script']} {' '.join(step.get('args', []))} ({s['seconds']} s)"
              + ("" if s["exit"] == 0 else "\n      " + "\n      ".join(s["tail"])), flush=True)
        if s["exit"]:
            ok = False
            break
        done[ident] = {"wrote": s["wrote"], "read": s["read"]}
        done_file.write_text(json.dumps(done))
    res = {"item": item["item"], "page": item["page"], "model_name": name, "all_steps_ran": ok, "run_seconds": round(sum(s["seconds"] for s in steps), 1), "steps": steps}
    res["gates"] = gate_tables(root, sorted({w for s in steps for w in s.get("wrote", [])}))
    res["inputs"] = sorted({f for s in steps for f in s.get("read", {}).get("inputs", [])})
    res["code"] = sorted({f for s in steps for f in s.get("read", {}).get("code", [])})
    res["input_sha256"] = input_hashes(work, res["inputs"])
    out = root / item["output"]
    if ok and not out.is_file():
        res["missing_output"] = item["output"]
        print(f"[{key}] the steps ran but {item['output']} is not there")
    elif ok and reference and (reference / item["page"]).is_file():
        c = res["compare"] = compare(out, reference / item["page"], name)
        print(f"[{key}] 1 size {c['page_mm']['same']} {c['page_mm']['new']}  2 fonts {c['fonts']['same']}  3 words {c['words']['same_in_order']} ({c['words']['new']})  "
              f"4 numbers {c['numbers']['same']} ({c['numbers']['new']})  5 gates {res['gates']['rows']} rows, {res['gates']['failed']} failed  6 pixels {c['pixels_300dpi']}")
    return res


def manifest(repo: Path | None = None, only: list[str] | None = None) -> dict:
    """The item files and their recorded results (replay/results/) as one list, in the form of the shipped manifest.json."""
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None      # noqa: E731
    ident = lambda s: json.dumps([s["script"], s.get("args", []), s.get("env", {}), s.get("base")], sort_keys=True)   # noqa: E731
    ITEMS, order = items(), ["fig", "edfig", "edtable", "suppfig", "supptable"]
    keys = sorted(only or ITEMS, key=lambda k: (order.index(re.sub(r"\d+$", "", k)), int(re.search(r"\d+$", k).group())))
    users = collections.defaultdict(list)                                        # a step -> the items that run it
    for k in keys:
        for s in ITEMS[k]["steps"]:
            users[ident(s)].append(k)
    out, pins, shared, differing, refs, renderings = {}, {}, {}, set(), set(), {}
    for k in keys:
        it = ITEMS[k]
        rf = REPLAY / "results" / f"{k}.json"
        res = json.loads(rf.read_text()) if rf.exists() else {}
        steps = []
        for s in it["steps"]:
            e = {x: s[x] for x in ("script", "args", "env", "kind", "base", "panel", "replaced_by") if s.get(x)}
            others = [u for u in users[ident(s)] if u != k]
            if others:                                                           # runs once when these items are drawn in one folder
                e["also_in"] = others
                shared[ident(s)] = {**{x: s[x] for x in ("script", "args", "env") if s.get(x)}, "items": users[ident(s)]}
            steps.append(e)
        base_steps = next((i for i, s in enumerate(steps) if s.get("kind") == "in_place"), len(steps))
        tools = sorted({"R" if s["script"].endswith(".R") else "Python" for s in steps}
                       | ({"headless Chromium", "Arial font files"} if any(s["script"].startswith("fig1svg/") for s in steps) else set())
                       | ({"Arial font files"} if any(s["script"].startswith("supp/build_suppfig") for s in steps) else set())
                       | ({"tectonic or XeLaTeX", "Arial font files"} if any(s["script"].startswith("supp/") and not s["script"].startswith("supp/build_suppfig") for s in steps) else set()))
        c = res.get("compare", {})
        px = c.get("pixels_300dpi", {})
        refs.add(res.get("reference"))
        if px.get("rendering"):
            renderings[json.dumps(px["rendering"], sort_keys=True)] = px["rendering"]
        out[k] = {"item": it["item"], "page": it["page"], "output": it["output"], "command": f"python figures/replay/replay.py {k} --work work/figures-{k}",
                  "steps": steps, "base_steps": base_steps, "in_place_steps": len(steps) - base_steps, **({"copies": it["copies"]} if it.get("copies") else {}),
                  "tools": tools, "inputs": res.get("inputs"), "code": res.get("code"),
                  "pixels_300dpi": {"differing": px.get("differing"), "percent": px.get("percent"), "largest_level_difference": px.get("largest_level_difference"),
                                    "renderer": px.get("rendering", {}).get("renderer"), "why": it.get("pixel_note")} if res else None,
                  "gate_note": it.get("gate_note"),
                  "recorded": {"replayed": bool(res.get("all_steps_ran")), "seconds": res.get("run_seconds"), "model_name": res.get("model_name"),
                               "same_page_size": c.get("page_mm", {}).get("same"), "same_fonts": c.get("fonts", {}).get("same"),
                               "same_words_in_order": c.get("words", {}).get("same_in_order"), "same_numbers": c.get("numbers", {}).get("same"),
                               "gate_rows": res.get("gates", {}).get("rows"), "gate_rows_failed": res.get("gates", {}).get("failed")} if res else None}
        for f in res.get("inputs") or []:                                        # the hash the run recorded; of the file in --repo for a result without one
            h = (res.get("input_sha256") or {}).get(f) or (sha(repo / f) if repo else None)
            if pins.setdefault(f, h) != h:
                differing.add(f)
    done = [k for k, e in out.items() if e["recorded"] and e["recorded"]["replayed"] and e["recorded"]["same_words_in_order"] and e["recorded"]["same_numbers"]]
    return {"what": "How each figure and table of the paper is drawn from the public inputs; written by figures/replay/replay.py --manifest "
                    "from replay/items/ and the recorded results in replay/results/",
            "model_name": SHOWN, "identifier": NAME,
            "reference": sorted(str(r) for r in refs if r) or None,
            "comparison": {"decides": "An item counts as replayed when its page has the reference page's size, its embedded fonts, its words in order and its "
                                      "printed numbers, and no value gate failed (the scripts compare every drawn and printed value with values.json and stop "
                                      "when one differs).",
                           "pixels": "The differing pixels of each item (pixels_300dpi) are a reference only. A count holds for the rendering named here; another "
                                     "renderer or version gives another count, also where this one finds none.",
                           "rendering": list(renderings.values())[0] if len(renderings) == 1 else list(renderings.values())},
            "items_listed": len(out), "items_replayed_with_the_same_text_and_numbers": done,
            "shared_steps": sorted(shared.values(), key=lambda x: (x["script"], x.get("args", []))),
            "input_sha256": dict(sorted(pins.items())), **({"inputs_read_with_different_bytes_by_two_items": sorted(differing)} if differing else {}),
            "held_back": held_back(),
            "items": out}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("keys", nargs="*")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--manifest", action="store_true", help="write replay/manifest.json from the item files and the recorded results")
    ap.add_argument("--work", type=Path, default=paths.work("figures"), help="the run folder (default: paths.work('figures'))")
    ap.add_argument("--repo", type=Path, default=Path(os.environ["CW_REPO"]) if os.environ.get("CW_REPO") else paths.data("figures"),
                    help="the inputs: values.json, root/ and results/ (default: CW_REPO, else paths.data('figures'))")
    ap.add_argument("--keep", action="store_true", help="go on in an existing run folder")
    ap.add_argument("--reference", type=Path, help="a folder holding the published pages (fig1.pdf, edfig4.pdf, ...)")
    ap.add_argument("--record", action="store_true", help="write the result to replay/results/<key>.json")
    ap.add_argument("--reference-name", help="what the reference pages are (for instance the article's version); recorded with the result")
    ap.add_argument("--compare-only", action="store_true", help="the items were replayed in this run folder: compare their pages with the reference again, run no step")
    ap.add_argument("--upto", type=int, help="run only the first N steps of the item (one item)")
    ap.add_argument("--output", help="compare this file under the root instead of the item's output (one item)")
    ap.add_argument("--rscript", default=os.environ.get("CW_RSCRIPT", "Rscript"))
    ap.add_argument("--python", default=os.environ.get("CW_PYTHON", sys.executable))
    ap.add_argument("--tectonic", default=os.environ.get("CW_TECTONIC", "tectonic"))
    ap.add_argument("--model-name", default=os.environ.get("CW_MODEL_NAME", SHOWN),
                    help=f"the model's name on the pages (default {SHOWN}; {NAME} is the identifier the code and the inputs are written with)")
    a = ap.parse_args()
    check_name(a.model_name)
    ITEMS = items()
    if a.manifest:
        m = manifest(a.repo.resolve() if a.repo.exists() else None, a.keys)
        (REPLAY / "manifest.json").write_text(json.dumps(m, indent=1, ensure_ascii=False) + "\n")
        print(f"{REPLAY / 'manifest.json'}: {m['items_listed']} items, {len(m['items_replayed_with_the_same_text_and_numbers'])} replayed with the same text and numbers, "
              f"{len(m['input_sha256'])} input files")
        return
    if a.list or not a.keys:
        for k, it in ITEMS.items():
            print(f"{k:12s} {it['item']:28s} {it['page']:16s} {len(it['steps'])} steps")
        return
    unknown = [k for k in a.keys if k not in ITEMS]
    if unknown:
        sys.exit(f"no such item: {unknown}; --list shows them")
    repo, work = a.repo.resolve(), a.work.resolve()
    absent = {f: why for f, why in held_back().items() if not (repo / f).exists()}
    keys = list(a.keys)
    if absent and not a.compare_only:
        m = json.loads((REPLAY / "manifest.json").read_text())["items"]
        for k in [k for k in keys if set(m.get(k, {}).get("inputs") or []) & set(absent)]:
            print(f"[{k}] not replayed: {', '.join(f'{f} ({why})' for f, why in absent.items() if f in m[k]['inputs'])}")
            keys.remove(k)
        if not keys:
            return
    if not (a.keep and (work / "root").is_dir()) and not a.compare_only:
        check_repo(repo)
        s = setup(work, repo, a.model_name)
        (work / "setup.json").write_text(json.dumps(s, indent=1))
        print(f"run folder {work}: {s['scripts']} scripts staged, inputs from {repo}", flush=True)
    had = json.loads((work / "setup.json").read_text()).get("model_name", SHOWN) if (work / "setup.json").exists() else SHOWN
    if had != a.model_name:
        sys.exit(f"this run folder was set up with the name {had!r}; use a new folder for {a.model_name!r}")
    # full paths, found on the caller's PATH: a step and the programs it starts run with a clean PATH and with these names
    needs_r = any(s["script"].endswith(".R") for k in keys for s in ITEMS[k]["steps"])
    tools = {k: shutil.which(v) or v for k, v in (("rscript", a.rscript), ("python", a.python), ("tectonic", a.tectonic))}
    absent = [f"{k} ({v})" for k, v in tools.items() if (k == "python" or (k == "rscript" and needs_r)) and not Path(v).is_file()]
    if absent and not a.compare_only:
        sys.exit(f"not found: {', '.join(absent)}; activate the figure environment or give --rscript / --python")
    (work / "results").mkdir(exist_ok=True)
    for k in keys:
        if a.compare_only:
            if not (a.reference and (work / "results" / f"{k}.json").exists()):
                sys.exit(f"--compare-only needs --reference and a finished replay of {k} in {work}")
            res = json.loads((work / "results" / f"{k}.json").read_text())
            out = work / "root" / ITEMS[k]["output"]
            if not (res.get("all_steps_ran") and out.is_file() and (a.reference / ITEMS[k]["page"]).is_file()):
                sys.exit(f"{k}: no finished replay, no output or no reference page")
            c = res["compare"] = compare(out, a.reference.resolve() / ITEMS[k]["page"], a.model_name)
            print(f"[{k}] 1 size {c['page_mm']['same']} {c['page_mm']['new']}  2 fonts {c['fonts']['same']}  3 words {c['words']['same_in_order']} ({c['words']['new']})  "
                  f"4 numbers {c['numbers']['same']} ({c['numbers']['new']})  5 gates {res['gates']['rows']} rows, {res['gates']['failed']} failed  6 pixels {c['pixels_300dpi']}")
        else:
            res = run_item(k, ITEMS[k], work, tools, a.reference.resolve() if a.reference else None, a.upto, a.output, a.model_name)
        if a.reference_name and "compare" in res:
            res["reference"] = a.reference_name
        (work / "results" / f"{k}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
        if a.record and not (a.upto or a.output):
            keep = {x: res[x] for x in ("item", "page", "model_name", "reference", "all_steps_ran", "run_seconds", "gates", "inputs", "input_sha256", "code") if x in res}
            keep["steps"] = [{x: s[x] for x in ("script", "args", "env", "kind", "base", "panel", "replaced_by", "seconds", "wrote", "read") if x in s} for s in res["steps"]]
            if "compare" in res:
                keep["compare"] = res["compare"]
            (REPLAY / "results").mkdir(parents=True, exist_ok=True)
            (REPLAY / "results" / f"{k}.json").write_text(json.dumps(keep, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
