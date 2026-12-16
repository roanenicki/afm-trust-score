"""Checks of the score: known truth, controlled damage, and use as a reward."""
import numpy as np
import pandas as pd
from scipy.ndimage import laplace
from scipy.stats import spearmanr

from afm_trust import level, score
from simulate import DEFECTS, LADDER, scan, surface


def simple_rivals(f):
    """Usual single-image quality numbers, for comparison."""
    z = level(f)
    c = np.corrcoef(z[:-1].ravel(), z[1:].ravel())[0, 1]
    return {"roughness (Sq)": z.std(), "sharpness (Laplacian)": laplace(z).var(),
            "line-to-line correlation": c}


def plane_level(z):
    """Remove one plane, as an operator would: jumps between lines stay visible."""
    y, x = np.mgrid[-1:1:z.shape[0] * 1j, -1:1:z.shape[1] * 1j]
    z = z - z.mean()
    return z - (z * x).sum() / (x * x).sum() * x - (z * y).sum() / (y * y).sum() * y


def fidelity(f, truth, lines_fixed=False):
    """Correlation of the trace with the true surface: the answer the score must guess."""
    fix = level if lines_fixed else plane_level
    return np.corrcoef(fix(f).ravel(), fix(truth).ravel())[0, 1]


def damage_ladder(seeds=5, n=256):
    """Make one defect worse step by step. The score should fall every time."""
    rows = []
    for d in DEFECTS:
        for s in range(seeds):
            z = surface(n, rng=s)
            for i, v in enumerate(LADDER[d]):
                f, b = scan(z, **{"noise": 0.02, d: v}, lag_px=0, rng=100 + s)
                rows.append({"defect": d, "seed": s, "level": i, "score": score(f, b)["score"]})
    t = pd.DataFrame(rows)
    rho = t.groupby(["defect", "seed"]).apply(lambda g: spearmanr(g.level, -g.score).statistic, include_groups=False)
    return t, rho.groupby("defect").mean()


def mixed_test(count=300, n=256, seed=101):
    """Random mixtures of defects and surfaces. Does each number rank the images by true fidelity?

    Seed 1 was used while designing the score; the default seed was not.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(count):
        z = surface(n, rms=rng.uniform(0.05, 0.4), corr_px=np.exp(rng.uniform(np.log(1.5), np.log(50))), rng=rng)
        rms = z.std()
        on = rng.random(6) < 0.4
        kw = {"noise": rms * 10 ** rng.uniform(-1.5, 0.7), "blunt_tip": on[1] * rng.uniform(1, 10),
              "line_jumps": on[2] * rms * rng.uniform(0.2, 4), "scars": int(on[3] * rng.integers(3, 60)),
              "interference": on[4] * rms * rng.uniform(0.2, 3), "slow_feedback": on[5] * rng.uniform(1, 25)}
        f, b = scan(z, **kw, lag_px=0, rng=rng)
        rows.append({"fidelity": fidelity(f, z), "fidelity_lines_fixed": fidelity(f, z, True),
                     "trust score": score(f, b)["score"], **simple_rivals(f)})
    t = pd.DataFrame(rows)
    truths = ["fidelity", "fidelity_lines_fixed"]
    rho = pd.DataFrame({k: t.drop(columns=truths).apply(lambda c: spearmanr(c, t[k]).statistic) for k in truths})
    return t, rho.sort_values("fidelity", ascending=False)


def damage_real(f, b, kind, strength, rng=None):
    """Add a defect to a real scan. strength is in units of the scan's own roughness."""
    rng = np.random.default_rng(rng)
    f, b = np.nan_to_num(f).copy(), np.nan_to_num(b).copy()
    s = level(f).std()
    if kind == "noise":
        f += strength * s * rng.standard_normal(f.shape); b += strength * s * rng.standard_normal(b.shape)
    elif kind == "line_jumps":
        j = rng.normal(0, strength * s, (len(f), 1)); f += j; b += j
    elif kind == "scars":
        for a in (f, b):
            for _ in range(int(strength * len(f) * 0.1)):
                y, x0 = rng.integers(1, len(f) - 1), rng.integers(0, f.shape[1] * 3 // 4)
                a[y, x0:x0 + rng.integers(f.shape[1] // 8, f.shape[1] // 2)] += rng.choice([-1, 1]) * 8 * s
    else:
        raise ValueError(kind)
    return f, b


def real_ladder(scans, levels=(0, 0.25, 0.5, 1, 2)):
    rows = []
    for sc in scans:
        for kind in ("noise", "line_jumps", "scars"):
            for i, v in enumerate(levels):
                f, b = damage_real(sc["forward"], sc["backward"], kind, v, rng=i) if v else (sc["forward"], sc["backward"])
                rows.append({"name": sc["name"], "defect": kind, "level": i, "score": score(f, b)["score"]})
    return pd.DataFrame(rows)


def virtual_scan(z, speed, gain, rng=None):
    """Toy microscope. Fast scans add noise and lag; low gain smears; high gain rings."""
    s = z.std()
    noise = s * (0.05 * np.sqrt(speed) + 0.03 * gain ** 2)
    ring = s * max(0.0, gain - 2.5) * 0.8
    return scan(z, noise=noise, slow_feedback=1.5 * speed / gain, interference=ring,
                line_jumps=s * 0.4 / speed, lag_px=0, rng=rng)


def tune(budget=15, seed=0, n=192):
    """Tune speed and gain using only the score as reward, then compare with the true best setting."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel

    rng = np.random.default_rng(seed)
    z = surface(n, rng=seed + 50)
    grid = np.array([(s, g) for s in np.geomspace(0.3, 20, 14) for g in np.geomspace(0.3, 5, 14)])
    logg = np.log(grid)
    truth = np.array([fidelity(virtual_scan(z, *p, rng=7)[0], z) for p in grid])
    tried = list(rng.choice(len(grid), 5, replace=False))
    reward = lambda i: score(*virtual_scan(z, *grid[i], rng=rng))["score"]
    got = [reward(i) for i in tried]
    while len(tried) < budget:
        gp = GaussianProcessRegressor(RBF([1.0, 1.0], (0.2, 10)) + WhiteKernel(0.01, (1e-4, 1)), normalize_y=True).fit(logg[tried], got)
        mu, sd = gp.predict(logg, return_std=True)
        ucb = mu + 1.5 * sd; ucb[tried] = -np.inf
        i = int(np.argmax(ucb)); tried.append(i); got.append(reward(i))
    best = tried[int(np.argmax(got))]
    return {"chosen_speed": grid[best][0], "chosen_gain": grid[best][1], "fidelity_chosen": truth[best],
            "fidelity_best_possible": truth.max(), "fidelity_random_setting": truth.mean()}
