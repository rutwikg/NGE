"""Train a neural shell element on element-level data (energy + force, Sobolev style).

python -m nge_shell.nge.train --data data/plastic_small --out models/nse_plastic_small.pt
Simulations with seed >= --val-from are held out for validation.
--kinematics large trains the corotational element (model_large.py) on data with the converged
incompatible modes: W(d, alpha) at the classical alpha, with dW/dalpha = 0 as an extra label.
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

from .model import ARCHS_RATE, ARCHS, NeuralShellElement
from .model_large import ARCHS_RATE_LARGE, ARCHS_LARGE, NeuralShellElementLarge

ROT = torch.tensor([0, 0, 0, 1, 1, 1] * 4, dtype=torch.bool)
# DOFs the network acts on (u, v, tx, ty); w and tz forces come only from the classical
# transverse shear and drilling term, so they are exact and left out of loss and metrics
LEARNED = torch.tensor([1, 1, 0, 1, 1, 0] * 4, dtype=torch.bool)


def keep_mask(z, sigma=520.0, ebar_max=0.5, u_max=0.3, f_max=5.0, alpha_max=1.0):
    """Samples with physical classical labels. The large-deformation runs contain a few collapsed
    elements (ebar up to 59, |u|/L up to 9) and ~100 samples whose normalised force exceeds 5,
    i.e. stresses several times yield; they would dominate a squared loss. In ~0.1% of samples the
    incompatible modes run away (|alpha| up to 1e3 times the largest nodal translation, median 0.08):
    plastic mechanisms carried by the modes, kept out of the training set."""
    xl = z["xl"]
    L = np.sqrt(0.5 * np.abs((xl[:, 2, 0] - xl[:, 0, 0]) * (xl[:, 3, 1] - xl[:, 1, 1])
                             - (xl[:, 2, 1] - xl[:, 0, 1]) * (xl[:, 3, 0] - xl[:, 1, 0])))
    s = (sigma * z["t"].ravel() * L)[:, None].repeat(24, 1)
    s[:, ROT.numpy()] *= L[:, None]
    with np.errstate(invalid="ignore"):
        fn = np.abs(z["f"] / s).max(1)
        return (np.isfinite(fn) & np.isfinite(z["psi"]) & (fn <= f_max)
                & (z["state"][..., 3::4].max((1, 2)) <= ebar_max)
                & (np.abs(z["d"][:, 0::6]).max(1) / L <= u_max)
                & (np.abs(z["alpha"]).max(1) <= alpha_max * np.abs(z["d"][:, 0::6]).max(1)
                   if "alpha" in z else True))


def load(folder, val_from, clean=False):
    tr, va = {}, {}
    n_all = n_kept = 0
    for p in sorted(Path(folder).glob("sim_*.npz")):
        z = np.load(p)
        tgt = va if int(z["seed"]) >= val_from else tr
        keep = keep_mask(z) if clean else slice(None)
        n_all += len(z["d"])
        for k in ("xl", "t", "state", "d", "f", "psi", "plastic", "alpha", "dt"):
            if k in z:
                tgt.setdefault(k, []).append(z[k][keep])
        n_kept += len(tgt["d"][-1])
    if clean:
        print(f"clean: kept {n_kept} of {n_all} samples ({n_kept / n_all:.2%})")
    cat = lambda D: {k: np.concatenate(v) for k, v in D.items()}
    return cat(tr), cat(va)


def to_torch(D, device, dtype):
    return {k: torch.tensor(v, device=device, dtype=torch.bool if k == "plastic" else dtype) for k, v in D.items()}


def normalise_force(f, t, L, sigma):
    """Dimensionless element force: translations / (sigma t L), moments / (sigma t L^2)."""
    s = (sigma * t * L)[:, None].expand(-1, 24).clone()
    s[:, ROT.to(f.device)] *= L[:, None]
    return f / s


@torch.no_grad()
def fit_scales(model, D):
    """Reduced-state feature scales from the training data (kinematic inputs are scaled physically)."""
    red = torch.cat([model.reduced_state(D["state"][i:i + 200000]) for i in range(0, len(D["state"]), 200000)])
    model.s_red.copy_(red.reshape(-1, red.shape[-1]).std(0) + 1e-6)


def in_range(D, max_ebar, max_psi_hat=1.0):
    """Keep samples inside the small-deformation regime: plastic strain of the state below
    max_ebar, and dimensionless energy psi / (sigma_ref t A) below max_psi_hat (~10 % strain)."""
    xl = D["xl"].astype(np.float64)
    area = 0.5 * np.abs((xl[:, 2, 0] - xl[:, 0, 0]) * (xl[:, 3, 1] - xl[:, 1, 1])
                        - (xl[:, 2, 1] - xl[:, 0, 1]) * (xl[:, 3, 0] - xl[:, 1, 0]))
    psi_hat = D["psi"] / (520.0 * D["t"] * area)
    keep = (D["state"][..., 3::4].max(axis=(1, 2)) <= max_ebar) & (np.abs(psi_hat) <= max_psi_hat)
    return {k: v[keep] for k, v in D.items()}


def model_force(model, D, idx, create_graph=False):
    """W, f (B,24) and, for the large element, dW/dalpha_hat (else None)."""
    d = D["d"][idx].clone().requires_grad_(True)
    if isinstance(model, NeuralShellElementLarge):
        a = D["alpha"][idx] / model.size(D["xl"][idx])[:, None]
        return model.force_da(d, a.clone(), D["xl"][idx], D["t"][idx], D["state"][idx], create_graph,
                              D["dt"][idx] if "dt" in D else None)
    dt = D["dt"][idx] if "dt" in D else None
    W, f = model.force(d, D["xl"][idx], D["t"][idx], D["state"][idx], create_graph, dt)
    return W, f, None


def evaluate(model, D, s_f, s_psi, bs=20000):
    errs, num, den, e_psi, e_a = [], 0.0, 0.0, 0.0, 0.0
    for i in range(0, len(D["d"]), bs):
        sl = slice(i, i + bs)
        W, f, fa = model_force(model, D, sl)
        L = model.size(D["xl"][sl])
        if fa is not None:
            e_a += ((fa / (model.sigma_ref * D["t"][sl, None] * L[:, None] ** 2) / s_f[~ROT.to(s_f.device)].mean()) ** 2).sum().item()
        fn = (normalise_force(f, D["t"][sl], L, model.sigma_ref) / s_f)[:, LEARNED.to(f.device)]
        fl = (normalise_force(D["f"][sl], D["t"][sl], L, model.sigma_ref) / s_f)[:, LEARNED.to(f.device)]
        num += ((fn - fl) ** 2).sum().item()
        den += (fl**2).sum().item()
        errs.append(((fn - fl).norm(dim=1).detach(), fl.norm(dim=1)))
        ps = W / (model.sigma_ref * D["t"][sl] * L**2)
        pl = D["psi"][sl] / (model.sigma_ref * D["t"][sl] * L**2)
        del W, f, fa
        e_psi += (((ps.detach() - pl) / s_psi) ** 2).sum().item()
    en = torch.cat([e[0] for e in errs]).detach()
    ln = torch.cat([e[1] for e in errs])
    errs = en / ln.clamp_min(0.1 * ln.median())  # floor: unloaded elements would dominate otherwise
    return {"rel_force_rmse": math.sqrt(num / den), "median_rel_force": errs.median().item(),
            "p95_rel_force": errs.quantile(0.95).item() if len(errs) < 16_000_000 else float("nan"),
            "psi_mse": e_psi / len(D["d"]), "alpha_rms": math.sqrt(e_a / len(D["d"]) / 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/plastic_small")
    ap.add_argument("--out", default="models/nse_plastic_small.pt")
    ap.add_argument("--val-from", type=int, default=360)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--w-psi", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-ebar", type=float, default=0.15)
    ap.add_argument("--gpu-mem", type=float, default=0.7, help="cap on the GPU memory fraction")
    ap.add_argument("--encoder", choices=["mpnn", "gatv2", "femat"], default="femat")
    ap.add_argument("--rel-floor", type=float, default=0.0,
                    help="> 0: relative force loss, each sample divided by its mean squared label + floor^2 "
                         "(the absolute loss under-weights small-strain, mostly elastic, samples)")
    ap.add_argument("--correction", choices=["affine", "softplus2", "overstress", "bounded", "infconv"], default="affine")
    ap.add_argument("--kinematics", choices=["small", "large"], default="small")
    ap.add_argument("--clean", action="store_true", help="drop unphysical samples (keep_mask)")
    ap.add_argument("--warmup-energy", type=int, default=3,
                    help="epochs trained on the energy alone before the force term is added (as in the paper)")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev, dt = "cuda", torch.float32
    torch.cuda.set_per_process_memory_fraction(a.gpu_mem)
    tr_np, va_np = load(a.data, a.val_from, a.clean)
    n0 = len(tr_np["d"])
    tr_np, va_np = in_range(tr_np, a.max_ebar), in_range(va_np, a.max_ebar)
    print(f"kept {len(tr_np['d'])} of {n0} training samples with ebar <= {a.max_ebar}")
    tr, va = to_torch(tr_np, dev, dt), to_torch(va_np, dev, dt)
    print(f"train {len(tr['d'])} samples ({tr['plastic'].float().mean():.0%} plastic), val {len(va['d'])}")
    if a.kinematics == "large":
        if a.correction not in ARCHS_LARGE or ("dt" in tr and a.correction not in ARCHS_RATE_LARGE):
            a.correction = "bounded"
        model = NeuralShellElementLarge(n_state=tr["state"].shape[-1], encoder=a.encoder,
                                        correction=a.correction, rate="dt" in tr).to(dev, dt)
    else:
        rate = "dt" in tr
        if rate and a.correction not in ARCHS_RATE:
            a.correction = "bounded"
        if rate:
            print(f"rate-dependent data (dt present): {a.correction} correction with dt input")
        model = NeuralShellElement(n_state=tr["state"].shape[-1], encoder=a.encoder, correction=a.correction,
                                   rate=rate).to(dev, dt)
    arch = (ARCHS_RATE_LARGE[a.correction] if model.rate else ARCHS_LARGE[a.correction]) if a.kinematics == "large" else ARCHS_RATE[a.correction] if getattr(model, "rate", False) \
        else ARCHS[a.correction]
    fit_scales(model, tr)
    with torch.no_grad():
        L = model.size(tr["xl"])
        s_f = normalise_force(tr["f"], tr["t"], L, model.sigma_ref).std(0) + 1e-9
        s_psi = (tr["psi"] / (model.sigma_ref * tr["t"] * L**2)).std() + 1e-12
    print(f"encoder {a.encoder}, params {sum(p.numel() for p in model.parameters())}, batch {a.bs}, lr {a.lr}")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-5)
    n = len(tr["d"])
    steps = a.epochs * (n // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.05,
                                                final_div_factor=100)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    for ep in range(a.epochs):
        t0 = time.time()
        perm = torch.randperm(n, device=dev)
        tot = 0.0
        model.train()
        for i in range(n // a.bs):
            idx = perm[i * a.bs:(i + 1) * a.bs]
            xl, t = tr["xl"][idx], tr["t"][idx]
            W, f, fa = model_force(model, tr, idx, create_graph=True)
            L = model.size(xl)
            fn = normalise_force(f, t, L, model.sigma_ref) / s_f
            fl = normalise_force(tr["f"][idx], t, L, model.sigma_ref) / s_f
            ps = W / (model.sigma_ref * t * L**2)
            pl = tr["psi"][idx] / (model.sigma_ref * t * L**2)
            l_psi = (((ps - pl) / s_psi) ** 2).mean()
            # phase 1 energy only; phase 2 ramps the force term in over 5 epochs (a step change
            # in the loss destabilised training)
            w_f = 0.0 if ep < a.warmup_energy else min(1.0, (ep - a.warmup_energy + 1 + i / max(1, n // a.bs)) / 5)
            e2 = ((fn - fl)[:, LEARNED.to(dev)] ** 2).mean(1)
            if a.rel_floor > 0:
                e2 = e2 / ((fl[:, LEARNED.to(dev)] ** 2).mean(1) + a.rel_floor**2)
            l_f = e2.mean()
            if fa is not None:     # equilibrium of the incompatible modes, membrane scale (alpha_hat enters the membrane strain)
                l_f = l_f + ((fa / (model.sigma_ref * t[:, None] * L[:, None] ** 2) / s_f[~ROT.to(s_f.device)].mean()) ** 2).mean()
            loss = (1 - w_f) * l_psi + w_f * (l_f + a.w_psi * l_psi)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
        model.eval()
        m = evaluate(model, va, s_f, s_psi)
        print(f"epoch {ep:3d} loss {tot / (n // a.bs):.3e} | val force rmse {m['rel_force_rmse']:.3%} "
              f"median {m['median_rel_force']:.3%} p95 {m['p95_rel_force']:.2%} psi {m['psi_mse']:.2e} "
              f"alpha {m['alpha_rms']:.2e} "
              f"| {time.time() - t0:.0f} s, peak GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB"
              + (" [energy warm-up]" if ep < a.warmup_energy else ""), flush=True)
        if ep >= a.warmup_energy and m["rel_force_rmse"] < best:
            best = m["rel_force_rmse"]
            torch.save({"state_dict": model.state_dict(), "n_state": tr["state"].shape[-1], "encoder": a.encoder, "correction": a.correction, "arch": arch,
                        "rate": getattr(model, "rate", False),
                        "s_f": s_f.cpu(), "s_psi": s_psi.cpu(), "val": m, "epoch": ep, "args": vars(a)}, a.out)
    print("best val force rmse", best)


if __name__ == "__main__":
    main()
