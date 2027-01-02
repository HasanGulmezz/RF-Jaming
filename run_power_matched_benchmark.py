"""Power-matched benchmark for the COM4573 RF jamming project.

Answers the open points of the first experiment (src/run_full_experiments.py):

1. Equal power information. The unit-energy I/Q input removes the frame power, while the
   `mean_power` feature keeps it. Every model is therefore run in two arms:
     no_power    CNN and Control MLP on unit-energy I/Q; feature models without `mean_power`
                 (the other seven features do not change when a frame is rescaled)
     with_power  the same inputs plus the same standardized `mean_power` value for every model
   A `power_only` reference (random forest on that single value) shows what power alone gives.
2. Tuning on each seed's own validation split, for all five models. Test predictions are stored
   but are never used to choose a setting.
3. A wider SVM grid. If the best setting is on the edge of the grid, the grid grows (two rounds).
4. Room to converge: up to 200 epochs, early stopping after 15 epochs without improvement.
5. Optional (--leakage): waveform split against random split, compared on the same seeds.

Usage
  python run_power_matched_benchmark.py --smoke      # small run on 2 epochs, checks the pipeline
  python run_power_matched_benchmark.py              # full run, continues where it stopped
  python run_power_matched_benchmark.py --leakage    # adds the split comparison

Needs numpy, scipy, scikit-learn and torch (all in requirements.txt). Results go to outputs/power_matched.
Every finished job is written to <out>/jobs, so an interrupted run loses at most the jobs in progress.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one thread per job, jobs run in parallel

import argparse
import hashlib
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
K = 5
NETS = ("CNN", "ControlMLP", "DeepMLP")
MODELS = NETS + ("RF", "SVM")
ARMS = ("no_power", "with_power")
BATCH, MAX_EPOCHS, PATIENCE = 64, 200, 15

SVM_C, SVM_G = [5.0, 25.0, 100.0, 400.0], [0.1, 0.25, 0.5, 1.0, 2.0]
GRIDS = {  # eight settings for each network and the forest, twenty for the (much faster) SVM
    "CNN": [dict(lr=lr, wd=wd, dropout=0.4) for lr, wd in product([1e-3, 3e-4], [1e-4, 5e-4, 2e-3, 5e-3])],
    "ControlMLP": [dict(lr=1e-3, wd=wd, dropout=d) for wd, d in product([0.0, 1e-4, 1e-3, 1e-2], [0.3, 0.6])],
    "DeepMLP": [dict(lr=lr, wd=wd, dropout=d) for lr, wd, d in product([1e-3, 3e-3], [0.0, 1e-4], [0.1, 0.3])],
    "RF": [dict(max_depth=d, min_samples_leaf=m) for d, m in product([None, 16], [1, 2, 4, 8])],
    "SVM": [dict(C=c, gamma=g) for c, g in product(SVM_C, SVM_G)],
}
POWER_ONLY_GRID = [dict(max_depth=None, min_samples_leaf=m) for m in (8, 32, 128)]


# ------------------------------------------------------------------ metrics (numpy only)
def confusion(y, p):
    return np.bincount(K * np.asarray(y) + np.asarray(p), minlength=K * K).reshape(K, K)


def macro_f1(cm):
    """Macro-F1 from confusion matrices of shape (..., K, K); an absent class scores 0."""
    cm = np.asarray(cm, dtype=float)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    den = cm.sum(-1) + cm.sum(-2)
    return np.divide(2 * tp, den, out=np.zeros_like(tp), where=den > 0).mean(-1)


def evaluate(y, p, snr):
    cm = confusion(y, p)
    out = dict(accuracy=float(np.trace(cm) / cm.sum()), macro_f1=float(macro_f1(cm)), confusion=cm.tolist(), per_snr=[])
    for s in np.unique(snr):
        c = confusion(y[snr == s], p[snr == s])
        rec = np.diag(c) / np.maximum(c.sum(1), 1)
        out["per_snr"].append(dict(snr_db=int(s), macro_f1=float(macro_f1(c)), recall=[float(v) for v in rec], confusion=c.tolist()))
    return out


def paired_bootstrap(y, group, p_a, p_b, n=2000, seed=0):
    """95% interval of macro-F1(a) - macro-F1(b), resampling whole test waveforms within each class."""
    gs, gi = np.unique(group, return_inverse=True)
    cls = np.array([y[gi == i][0] for i in range(len(gs))])
    cms = []
    for p in (p_a, p_b):
        c = np.zeros((len(gs), K, K))
        np.add.at(c, (gi, y, p), 1)
        cms.append(c)
    rng = np.random.default_rng(seed)
    w = np.zeros((n, len(gs)))
    for c in range(K):
        idx = np.where(cls == c)[0]
        w[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=n)
    d = macro_f1(np.einsum("ng,gij->nij", w, cms[0])) - macro_f1(np.einsum("ng,gij->nij", w, cms[1]))
    return [float(v) for v in np.percentile(d, [2.5, 97.5])]


# ------------------------------------------------------------------ data
def prepare_data(repo: Path, cache: Path, waveforms: int):
    if cache.exists():
        return
    sys.path.insert(0, str(repo / "src"))
    from dataset import generate_synthetic_dataset
    from features import FEATURE_NAMES, extract_handcrafted_features, l2_normalize_iq

    d = generate_synthetic_dataset(waveforms_per_class=waveforms, seed=42)  # same data as the first experiment
    f = extract_handcrafted_features(d["iq_raw"])
    assert FEATURE_NAMES[0] == "mean_power"
    # The no_power arm is only fair if the other seven features ignore a change of scale.
    g = extract_handcrafted_features(d["iq_raw"][:500] * 3.0)
    assert np.allclose(g[:, 1:], f[:500, 1:], rtol=1e-2, atol=1e-2), "a feature other than mean_power carries scale"
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp.npz")
    np.savez(tmp, iq=l2_normalize_iq(d["iq_raw"]), feats=f, y=d["labels"], snr=d["snrs"], group=d["group_ids"])
    tmp.replace(cache)


def split_indices(repo: Path, y, snr, group, seed: int, kind: str):
    if kind == "waveform":
        if str(repo / "src") not in sys.path:
            sys.path.insert(0, str(repo / "src"))
        from dataset import make_seed_grouped_split

        return make_seed_grouped_split(y, group, seed=seed)
    # Random 70/15/15 split by frame, stratified by class and SNR.
    rng, parts = np.random.default_rng(seed), ([], [], [])
    for c, s in product(np.unique(y), np.unique(snr)):
        i = rng.permutation(np.where((y == c) & (snr == s))[0])
        a, b = int(round(0.70 * len(i))), int(round(0.85 * len(i)))
        for part, v in zip(parts, (i[:a], i[a:b], i[b:])):
            part.append(v)
    return tuple(np.sort(np.concatenate(p)) for p in parts)


# ------------------------------------------------------------------ one job = one setting, one seed
def job_id(j):
    return "{model}-{arm}-{split}-s{seed}-".format(**j) + hashlib.sha1(json.dumps(j, sort_keys=True).encode()).hexdigest()[:10]


def build_net(model, cfg, with_power):
    import torch
    from torch import nn
    from models import FeatureDeepMLP, RawIQControlMLP, RFJammingCNN1D

    if model == "DeepMLP":
        return FeatureDeepMLP(input_dim=8 if with_power else 7, dropout=cfg["dropout"])
    if model == "ControlMLP":
        return RawIQControlMLP(input_dim=257 if with_power else 256, dropout=cfg["dropout"])
    net = RFJammingCNN1D(dropout=cfg["dropout"])
    if not with_power:
        return net

    class CNNWithPower(nn.Module):
        """The project's CNN; the power value joins the 128 pooled channels before the classifier."""

        def __init__(self, base):
            super().__init__()
            self.features, self.gap = base.features, base.gap
            self.classifier = nn.Sequential(nn.Linear(129, 64), nn.ReLU(), nn.Dropout(cfg["dropout"]), nn.Linear(64, K))

        def forward(self, x):  # x = 256 I/Q values followed by the power value
            z = self.gap(self.features(x[:, :256].reshape(-1, 2, 128))).squeeze(-1)
            return self.classifier(torch.cat([z, x[:, 256:]], 1))

    return CNNWithPower(net)


def train_net(j, x, y, tr, va, te, max_epochs):
    """Adam, plateau schedule and best-validation-loss checkpoint, as in the first experiment."""
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.set_flush_denormal(True)  # strong weight decay leaves denormal weights, which slow a CPU three times or more
    torch.manual_seed(j["seed"])  # before the network is built, so that the seed fixes its weights
    cfg = j["cfg"]
    net = build_net(j["model"], cfg, j["arm"] == "with_power")
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=5)
    ce = nn.CrossEntropyLoss()
    X, Y = torch.from_numpy(x), torch.from_numpy(y)
    tr_t = torch.from_numpy(tr)

    def logits(idx):
        net.eval()
        with torch.no_grad():
            return torch.cat([net(X[b]) for b in torch.from_numpy(idx).split(1024)])

    best, best_state, best_epoch, hist = float("inf"), None, 0, []
    for epoch in range(1, max_epochs + 1):
        net.train()
        total = 0.0
        for b in tr_t[torch.randperm(len(tr_t))].split(BATCH):
            opt.zero_grad()
            loss = ce(net(X[b]), Y[b])
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(b)
        vl = float(ce(logits(va), Y[torch.from_numpy(va)]))
        hist.append([total / len(tr), vl])
        sched.step(vl)
        if vl < best - 1e-4:
            best, best_epoch = vl, epoch
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        elif epoch - best_epoch >= PATIENCE:
            break
    net.load_state_dict(best_state)
    info = dict(epochs=len(hist), best_epoch=best_epoch, hit_limit=len(hist) == max_epochs, history=hist,
                params=sum(p.numel() for p in net.parameters()))
    return logits(va).argmax(1).numpy(), logits(te).argmax(1).numpy(), info


def run_job(j, repo, cache, jobs_dir, max_epochs):
    t0 = time.perf_counter()
    repo = Path(repo)
    if str(repo / "src") not in sys.path:
        sys.path.insert(0, str(repo / "src"))
    d = np.load(cache)
    y, snr, group = d["y"].astype(np.int64), d["snr"], d["group"]
    tr, va, te = split_indices(repo, y, snr, group, j["seed"], j["split"])
    f = d["feats"].astype(np.float64)
    f = ((f - f[tr].mean(0)) / f[tr].std(0)).astype(np.float32)  # statistics from the training part only
    power = f[:, :1]
    if j["arm"] == "power_only":
        x = power
    elif j["model"] in ("CNN", "ControlMLP"):
        x = d["iq"].astype(np.float32)
        if j["arm"] == "with_power":
            x = np.concatenate([x.reshape(len(x), -1), power], 1)
    else:
        x = f if j["arm"] == "with_power" else f[:, 1:]

    if j["model"] in NETS:
        pv, pt, info = train_net(j, x, y, tr, va, te, max_epochs)
    else:
        if j["model"] == "RF":
            from sklearn.ensemble import RandomForestClassifier

            clf = RandomForestClassifier(n_estimators=200, random_state=j["seed"], n_jobs=1, **j["cfg"])
        else:
            from sklearn.svm import SVC

            clf = SVC(kernel="rbf", cache_size=1000, **j["cfg"])
        clf.fit(x[tr], y[tr])
        pv, pt, info = clf.predict(x[va]), clf.predict(x[te]), {}
    info.update(val_macro_f1=float(macro_f1(confusion(y[va], pv))), seconds=round(time.perf_counter() - t0, 1))
    out = Path(jobs_dir) / (job_id(j) + ".npz")
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, meta=json.dumps(dict(job=j, info=info)), test_idx=te, test_pred=pt.astype(np.int8))
    tmp.replace(out)
    return j, info


def run_all(jobs, a, cache, jobs_dir):
    todo = [j for j in jobs if not (jobs_dir / (job_id(j) + ".npz")).exists()]
    print(f"{len(jobs)} jobs, {len(jobs) - len(todo)} already done")
    todo.sort(key=lambda j: MODELS.index(j["model"]))  # longest jobs first
    args = (str(a.repo), str(cache), str(jobs_dir), a.max_epochs)
    t0 = time.time()

    def report(n, j, info):
        left = (time.time() - t0) / n * (len(todo) - n) / 60
        print(f"[{n}/{len(todo)}] {j['model']:10s} {j['arm']:10s} seed {j['seed']} {j['cfg']} "
              f"val F1 {info['val_macro_f1']:.4f}, {info['seconds']} s, about {left:.0f} min left", flush=True)

    if a.workers <= 1:
        for n, j in enumerate(todo, 1):
            report(n, *run_job(j, *args))
        return
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
        for n, fut in enumerate(as_completed([ex.submit(run_job, j, *args) for j in todo]), 1):
            report(n, *fut.result())


# ------------------------------------------------------------------ selection and report
def load_job(jobs_dir, j):
    z = np.load(jobs_dir / (job_id(j) + ".npz"))
    m = json.loads(str(z["meta"]))
    return dict(cfg=j["cfg"], info=m["info"], idx=z["test_idx"], pred=z["test_pred"].astype(np.int64))


def choose(jobs_dir, jobs):
    """Best validation macro-F1; the first setting in grid order wins a tie."""
    return max((load_job(jobs_dir, j) for j in jobs), key=lambda r: r["info"]["val_macro_f1"])


def mk(model, arm, seed, cfg, split="waveform"):
    return dict(model=model, arm=arm, seed=seed, cfg=cfg, split=split)


def widen_svm(jobs, jobs_dir, rounds, run):
    """Grow a seed's SVM grid while its best C or gamma sits on an edge."""
    for _ in range(rounds):
        new = []
        for key in {(j["arm"], j["seed"]) for j in jobs if j["model"] == "SVM"}:
            mine = [j for j in jobs if j["model"] == "SVM" and (j["arm"], j["seed"]) == key]
            b = choose(jobs_dir, mine)["cfg"]
            cs, gs = sorted({j["cfg"]["C"] for j in mine}), sorted({j["cfg"]["gamma"] for j in mine})
            c2 = [cs[-1] * 4] if b["C"] == cs[-1] else [cs[0] / 4] if b["C"] == cs[0] else []
            g2 = [gs[-1] * 2] if b["gamma"] == gs[-1] else [gs[0] / 2] if b["gamma"] == gs[0] else []
            near_c = [c for c in cs if b["C"] / 5 <= c <= b["C"] * 5] + c2
            near_g = [g for g in gs if b["gamma"] / 2.5 <= g <= b["gamma"] * 2.5] + g2
            new += [mk("SVM", key[0], key[1], dict(C=c, gamma=g)) for c, g in product(near_c, near_g)
                    if c in c2 or g in g2]
        if not new:
            break
        run(new)
        jobs += new


def on_edge(model, best, jobs):
    """Names of numeric settings whose best value is the lowest or highest one tried (0 counts as a true end)."""
    out = []
    for k in best:
        vals = {j["cfg"][k] for j in jobs}
        if None in vals or len(vals) < 3:
            continue
        if best[k] == max(vals) or (best[k] == min(vals) and best[k] != 0 and not (model == "RF" and best[k] == 1)):
            out.append(k)
    return out


def summarize(a, jobs, jobs_dir, cache, out):
    d = np.load(cache)
    y, snr, group = d["y"].astype(np.int64), d["snr"], d["group"]
    R, keys = {}, sorted({(j["split"], j["arm"], j["model"]) for j in jobs})
    for sp, arm, m in keys:
        for s in a.seeds:
            mine = [j for j in jobs if (j["split"], j["arm"], j["model"], j["seed"]) == (sp, arm, m, s)]
            r = choose(jobs_dir, mine)
            r.update(evaluate(y[r["idx"]], r["pred"], snr[r["idx"]]), settings_tried=len(mine), on_edge=on_edge(m, r["cfg"], mine))
            R[sp, arm, m, s] = r

    def ms(sp, arm, m, f):
        v = [f(R[sp, arm, m, s]) for s in a.seeds]
        return float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else float("nan")

    def snr_f1(s_db):
        return lambda r: next(q["macro_f1"] for q in r["per_snr"] if q["snr_db"] == s_db)

    def compare(ka, kb):
        rows = []
        for s in a.seeds:
            ra, rb = R[ka + (s,)], R[kb + (s,)]
            assert np.array_equal(ra["idx"], rb["idx"])
            i = ra["idx"]
            rows.append(dict(seed=s, diff=ra["macro_f1"] - rb["macro_f1"], ci95=paired_bootstrap(y[i], group[i], ra["pred"], rb["pred"])))
        return rows

    pairs = []
    W = "waveform"
    for arm in ARMS:
        pairs += [(f"{arm}: CNN minus {m}", (W, arm, "CNN"), (W, arm, m)) for m in MODELS[1:]]
    pairs += [(f"{m}: with_power minus no_power", (W, "with_power", m), (W, "no_power", m)) for m in MODELS]
    comps = {name: compare(p, q) for name, p, q in pairs}

    L = ["# Power-matched benchmark", "",
         f"Seeds {a.seeds}; every setting chosen on that seed's own validation split. Mean ± SD over seeds on the test split.", "",
         "| Input | Model | Accuracy | Macro-F1 | F1 at −10 dB | F1 at 0 dB | F1 at +18 dB | Clean recall at −4 dB |",
         "|---|---|---|---|---|---|---|---|"]
    clean = lambda r: next(q["recall"][0] for q in r["per_snr"] if q["snr_db"] == -4)
    for sp, arm, m in sorted(keys, key=lambda k: (k[0] != W, (ARMS + ("power_only",)).index(k[1]), MODELS.index(k[2]))):
        c = [ms(sp, arm, m, f) for f in (lambda r: r["accuracy"], lambda r: r["macro_f1"], snr_f1(-10), snr_f1(0), snr_f1(18), clean)]
        L.append(f"| {arm}{'' if sp == W else ' (random split)'} | {m} | " + " | ".join(f"{u:.3f} ± {v:.3f}" for u, v in c) + " |")
    L += ["", "## Differences in macro-F1", "", "95% intervals resample whole test waveforms. An interval that contains 0 supports no ranking.", "",
          "| Comparison | " + " | ".join(f"Seed {s}" for s in a.seeds) + " |", "|---|" + "---|" * len(a.seeds)]
    for name, rows in comps.items():
        L.append(f"| {name} | " + " | ".join(f"{r['diff']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]" for r in rows) + " |")
    L += ["", "## Chosen settings", "", "| Input | Model | Seed | Setting | Tried | Still on the edge | Best epoch / epochs run |", "|---|---|---|---|---|---|---|"]
    for (sp, arm, m, s), r in R.items():
        ep = f"{r['info']['best_epoch']} / {r['info']['epochs']}" + (" (limit)" if r["info"]["hit_limit"] else "") if m in NETS else ""
        L.append(f"| {arm}{'' if sp == W else ' (random split)'} | {m} | {s} | {r['cfg']} | {r['settings_tried']} | {', '.join(r['on_edge']) or 'no'} | {ep} |")
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    drop = ("idx", "pred")
    payload = dict(seeds=a.seeds, max_epochs=a.max_epochs, waveforms_per_class=a.waveforms, comparisons=comps,
                   results=[dict(split=k[0], arm=k[1], model=k[2], seed=k[3], **{q: v for q, v in r.items() if q not in drop}) for k, r in R.items()])
    (out / "results.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print("\n".join(L), f"\n\nWritten to {out}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", type=Path, default=HERE)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 777])
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    p.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    p.add_argument("--waveforms", type=int, default=500, help="waveforms per class (500 in the project)")
    p.add_argument("--leakage", action="store_true")
    p.add_argument("--smoke", action="store_true", help="40 waveforms per class, 2 epochs, 1 seed, 1 setting per network")
    a = p.parse_args(argv)
    grids = dict(GRIDS)
    if a.smoke:
        a.seeds, a.max_epochs, a.waveforms = [42], 2, 40
        grids = {m: g[:1] if m in NETS else g[:2] for m, g in GRIDS.items()}
    a.repo = a.repo.resolve()
    out = (a.out or HERE / "outputs" / ("power_matched_smoke" if a.smoke else "power_matched")).resolve()
    jobs_dir = out / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    settings = dict(max_epochs=a.max_epochs, waveforms=a.waveforms)
    sf = out / "settings.json"
    if sf.exists() and json.loads(sf.read_text()) != settings:
        sys.exit(f"{out} holds a run with other settings ({sf.read_text()}); choose another --out")
    sf.write_text(json.dumps(settings))
    cache = out / "dataset.npz"
    prepare_data(a.repo, cache, a.waveforms)

    run = lambda js: run_all(js, a, cache, jobs_dir)
    jobs = [mk(m, arm, s, c) for s in a.seeds for arm in ARMS for m in MODELS for c in grids[m]]
    jobs += [mk("RF", "power_only", s, c) for s in a.seeds for c in POWER_ONLY_GRID]
    run(jobs)
    widen_svm(jobs, jobs_dir, 0 if a.smoke else 2, run)
    if a.leakage:  # the setting chosen on the waveform split is kept, only the split changes
        extra = []
        for s, m in product(a.seeds, ("CNN", "ControlMLP")):
            best = choose(jobs_dir, [j for j in jobs if (j["arm"], j["model"], j["seed"]) == ("no_power", m, s)])["cfg"]
            extra.append(mk(m, "no_power", s, best, split="random"))
        run(extra)
        jobs += extra
    summarize(a, jobs, jobs_dir, cache, out)


if __name__ == "__main__":
    main()
