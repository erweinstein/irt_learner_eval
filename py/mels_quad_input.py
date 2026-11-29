"""Builds rust/mels_quad's input from output/responses_more_19.csv, as R/04c_mels_quad.R does (accuracy scores of
the simulated tasks, 10 replicates per condition, 19 learners, cells with (near-)constant scores dropped), so the
condition bootstrap can run without R. Checked: the fit reproduces R/04c's log-likelihood (16,738.4337).

    python py/mels_quad_input.py <out.csv>

Eliot R. Weinstein
eliotw@uchicago.edu
erweinstein.com
"""
import csv
import math
import statistics as st
import sys
from collections import OrderedDict, defaultdict

L = ["glm", "glm_matched", "lasso", "ridge", "enet", "gam", "knn", "cart", "rf", "xgb_default", "xgb_tuned", "svm", "nnet",
     "stack", "lightgbm", "catboost", "bart", "lightgbm_tuned", "catboost_tuned"]
rows = list(csv.DictReader(open("output/responses_more_19.csv")))
present = {r["learner"] for r in rows}
L = [l for l in L if l in present]
a = []
for r in rows:
    if r["criterion"] == "acc" and r["source"] == "sim":
        try:
            s = float(r["score"])
        except ValueError:
            continue
        if math.isfinite(s):
            a.append((int(r["cond"]), r["learner"], s))
cells = defaultdict(list)
for c, l, s in a:
    cells[(c, l)].append(s)
drop = {k for k, v in cells.items() if len(v) > 1 and st.variance(v) < 1e-8}
a = [x for x in a if (x[0], x[1]) not in drop]
conds = sorted({c for c, _, _ in a})
idx = OrderedDict()
for c, l, _ in a:
    idx.setdefault((c, l), len(idx))
with open(sys.argv[1], "w") as f:
    f.write("learner,cond,cell,y\n")
    for c, l, s in a:
        f.write(f"{L.index(l)},{conds.index(c)},{idx[(c, l)]},{s!r}\n")
with open(sys.argv[1] + ".labels", "w") as f:
    f.write("learners," + ",".join(L) + "\nconds," + ",".join(map(str, conds)) + "\n")
print(f"{len(a)} scores, {len(L)} learners, {len(conds)} conditions, {len(idx)} cells")
