"""Copy inputs to the places where some exports expect them, inside the run's root.

    python replay/copy_inputs.py <from> <to> [<from> <to>...]

Step of the figure replay (figures/README.md).
Fig. 4: copies inputs to the places where later steps read them.
Fig. 5: copies inputs to the places where later steps read them.
Extended Data Fig. 8: copies inputs to the places where later steps read them.
"""
import csv
import hashlib
import os
import shutil
import sys

args = sys.argv[1:]
if not args or len(args) % 2:
    sys.exit(__doc__)
root = os.path.realpath(os.getcwd())
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()          # noqa: E731


def under_root(rel):
    path = os.path.realpath(os.path.join(root, rel))
    if os.path.isabs(rel) or os.path.commonpath([root, path]) != root:
        sys.exit(f"{rel}: not a relative path under the working folder")
    return path


for src_rel, dst_rel in zip(args[0::2], args[1::2]):
    src, dst = under_root(src_rel), under_root(dst_rel)
    table = os.path.join(root, "out", "replay", "copy_" + dst_rel.strip("/").replace("/", "_") + "_checks.csv")
    if not os.path.exists(src):
        sys.exit(f"{src_rel}: not there")
    if os.path.exists(dst) or os.path.exists(table):
        sys.exit(f"{dst_rel} (or its check table) exists; never overwrite")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    os.makedirs(os.path.dirname(table), exist_ok=True)
    if os.path.isdir(src):
        shutil.copytree(src, dst)
        pairs = [(os.path.join(dp, f), os.path.join(dst, os.path.relpath(os.path.join(dp, f), src))) for dp, _, fn in os.walk(src) for f in sorted(fn)]
    else:
        shutil.copy2(src, dst)
        pairs = [(src, dst)]
    rows = [(os.path.relpath(a, root), os.path.relpath(b, root), md5(a), md5(b), md5(a) == md5(b)) for a, b in sorted(pairs)]
    with open(table, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["source", "copy", "md5_source", "md5_copy", "pass"])
        w.writerows(rows)
    print(f"copied {src_rel} -> {dst_rel}: {len(rows)} files, {sum(r[4] for r in rows)} with the same md5")
    if not all(r[4] for r in rows):
        sys.exit("a copy differs from its source")
