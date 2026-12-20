# Step of the figure replay (figures/README.md).
# Fig. 6: writes the data tables that the panel scripts draw.
# Figure 6 page letter e (script letter d), third plot on the 331 day-2 progenitors. Writes data/fig6N_newchain/c_levels_r331.csv and c_r331.csv: copies of c_levels.csv
#   and c.csv (not edited) in which only the rows with metric r are replaced by values.json marker_baseline.larry_all. Levels: value, lo, hi = value, ci95[0], ci95[1]; differences likewise. The ig and auc lines are copied
#   byte for byte. No new statistics. Refuses to overwrite an existing output.
import json
import os
import sys

HOME = os.path.expanduser("~")
D = os.path.join(os.environ["CW_FIG_ROOT"], "data/fig6N_newchain")
VJ = os.path.join(os.environ["CW_REPO"], "values.json")

V = json.load(open(VJ))
LA = V["marker_baseline"]["larry_all"]
FS = V["fate_splits"]["larry"]["all"]["rows"]
assert LA["n_cells"] == 331, LA["n_cells"]

lev = {
    "marker": LA["marker"]["r"],
    "round0": LA["rows"]["round0"]["r"],
    "round2": LA["rows"]["round2"]["r"],
}
dif = {
    "round2": LA["differences"]["round2_minus_marker"]["r"],
    "round0": LA["differences"]["round0_minus_marker"]["r"],
}
assert lev["round0"]["value"] == FS["round 0"]["value"], (lev["round0"]["value"], FS["round 0"]["value"])
assert lev["round2"]["value"] == FS["round 2"]["value"], (lev["round2"]["value"], FS["round 2"]["value"])

EXP_LEV = {"marker": ("0.4155", "0.3278", "0.5016"), "round0": ("0.2922", "0.1897", "0.3846"), "round2": ("0.5479", "0.4599", "0.6268")}
EXP_DIF = {"round2": ("0.1324", "0.0478", "0.2144"), "round0": ("-0.1232", "-0.2156", "-0.0382")}


def trip(e):
    return (e["value"], e["ci95"][0], e["ci95"][1])


for k, exp in EXP_LEV.items():
    got = tuple("%.4f" % x for x in trip(lev[k]))
    assert got == exp, ("level", k, got, exp)
for k, exp in EXP_DIF.items():
    got = tuple("%.4f" % x for x in trip(dif[k]))
    assert got == exp, ("difference", k, got, exp)


def rewrite(src, dst, table):
    lines = open(src, "rb").read().decode("utf-8").splitlines(keepends=True)
    out, seen = [], []
    for ln in lines:
        f = ln.rstrip("\r\n").split(",")
        if f[0] == "r":
            row = f[1]
            v, lo, hi = trip(table[row])
            out.append("r,%s,%r,%r,%r\n" % (row, v, lo, hi))
            seen.append(row)
        else:
            out.append(ln)
    assert sorted(seen) == sorted(table), (src, seen)
    # ig, auc and the header byte-identical to the old file
    keep_old = [ln for ln in lines if not ln.startswith("r,")]
    keep_new = [ln for ln in out if not ln.startswith("r,")]
    assert keep_old == keep_new and len(out) == len(lines)
    if os.path.exists(dst):
        sys.exit("refusing to overwrite " + dst)
    with open(dst, "w", newline="") as fh:
        fh.write("".join(out))
    return out


a = rewrite(os.path.join(D, "c_levels.csv"), os.path.join(D, "c_levels_r331.csv"), lev)
b = rewrite(os.path.join(D, "c.csv"), os.path.join(D, "c_r331.csv"), dif)
sys.stdout.write("".join(a) + "".join(b))
print("export_marker_r331_20261125: all asserts pass")
