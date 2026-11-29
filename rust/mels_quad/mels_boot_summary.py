"""Summarizes the resumable condition bootstrap of mels_quad (--draw-file F --draws a:b).

    python rust/mels_quad/mels_boot_summary.py <fit.csv> <draws.csv> <labels> <out.csv>

fit.csv is mels_quad's full-data output (parameter, estimate, se). Conditions are resampled with replacement, so a
resampled data set's condition 0, which identifies the learner intercepts beta_l and (with condition variance
effects) the log within-cell variances tau_l, is a different condition in each draw. Those parameters are therefore
summarized only as contrasts with their mean over learners (beta_l - mean beta, tau_l - mean tau), which do not
depend on the reference condition; gamma_c (one per condition) is not summarized. alpha_l (log between-cell variance,
on the reported scale) and log sigma_omega are summarized as they are. Bootstrap SE: SD over the draws that
converged; interval: 2.5th and 97.5th percentiles (a percentile interval, a rough one with about 100 draws).

Eliot R. Weinstein
eliotw@uchicago.edu
erweinstein.com
"""
import csv
import statistics as st
import sys

fit = {r["parameter"]: r for r in csv.DictReader(open(sys.argv[1])) if not r["parameter"].startswith("#")}
draws = [r for r in csv.DictReader(open(sys.argv[2])) if r["ok"] == "1"]
labels = dict(line.strip().split(",", 1) for line in open(sys.argv[3]))
L = labels["learners"].split(",")


def q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, round(p * (len(v) - 1)))]


def contrast(get, l):
    return get(f"{l}") - st.mean(get(f"{k}") for k in range(len(L)))


out = []
for kind in ("alpha", "beta", "tau"):
    for l in range(len(L)):
        name = f"{kind}_learner_{l}"
        if kind == "alpha":
            est = float(fit[name]["estimate"]); se = fit[name]["se"]
            v = [float(d[name]) for d in draws]
            label = f"alpha_{L[l]}"
        else:
            est = float(fit[name]["estimate"]) - st.mean(float(fit[f"{kind}_learner_{k}"]["estimate"]) for k in range(len(L)))
            se = ""
            v = [float(d[name]) - st.mean(float(d[f"{kind}_learner_{k}"]) for k in range(len(L))) for d in draws]
            label = f"{kind}_{L[l]} - mean {kind}"
        out.append((label, est, se, st.stdev(v), q(v, 0.025), q(v, 0.975), len(v)))
v = [float(d["log_sigma_omega"]) for d in draws]
out.append(("log_sigma_omega", float(fit["log_sigma_omega"]["estimate"]), fit["log_sigma_omega"]["se"], st.stdev(v), q(v, 0.025), q(v, 0.975), len(v)))
with open(sys.argv[4], "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["parameter", "estimate", "hessian_se", "boot_se", "boot_lo", "boot_hi", "boot_ok"])
    w.writerows(out)
print(f"{len(draws)} draws converged")
