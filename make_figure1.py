#!/usr/bin/env python3
"""
Reproduce Fig. 1 of "Quantum Zeno and anti-Zeno effects as first-link transport
on the Krylov chain: Exact threshold for detuned parametric amplification".

The figure concerns the SL(2,R) Krylov chain (units hbar = 1, alpha = 1):

    b_n = alpha * sqrt(n (n + 2h - 1)),   a_n = gamma * (n + h),

whose survival probability is

    P0(t) = [1 + (alpha/Omega)^2 sinh^2(Omega t)]^(-2h),  Omega = sqrt(alpha^2 - gamma^2/4).

Panels
  (a) instantaneous decay rate gamma(t) = -d ln P0/dt, divided by Gamma0 = 4 h Omega
  (b) effective rate under checks every tau, Gamma(tau) = -ln P0(tau)/tau, divided by Gamma0;
      lines are the closed form, circles a direct numerical propagation of the chain (h = 1/2)
  (c) Zeno / anti-Zeno regions; boundary tau* = ln[alpha^2/(gamma^2 - 3 alpha^2)] / (2 Omega),
      squares are crossings extracted from the numerically propagated chain (h = 1/2)

Requirements: Python 3.8+, numpy, scipy, matplotlib.

Usage:
    python make_figure1.py                      # writes zeno_krylov_figure.png (about 1 minute)
    python make_figure1.py -o fig1.pdf          # any format matplotlib can write
    python make_figure1.py --skip-simulation    # closed forms only, no circles/squares (fast)
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply

ALPHA = 1.0

# ----------------------------------------------------------------------------- closed forms
def omega(g):
    """Omega = sqrt(alpha^2 - gamma^2/4); g is gamma/alpha."""
    return np.sqrt(ALPHA**2 - g**2 / 4)


def c_par(g):
    """c = alpha^2 / Omega^2."""
    return ALPHA**2 / omega(g) ** 2


def rate_ratio(x, g):
    """Gamma(tau)/Gamma0 as a function of x = Omega*tau (independent of h)."""
    return np.log1p(c_par(g) * np.sinh(x) ** 2) / (2 * x)


def inst_ratio(x, g):
    """gamma(t)/Gamma0 as a function of x = Omega*t (independent of h)."""
    c = c_par(g)
    return c * np.sinh(2 * x) / (2 * (1 + c * np.sinh(x) ** 2))


def tau_star(g):
    """Crossover check interval in units of 1/alpha, valid for sqrt(3) < gamma/alpha < 2."""
    return np.log(ALPHA**2 / (g**2 - 3 * ALPHA**2)) / (2 * omega(g))


# ----------------------------------------------------------------------------- simulation
def survival_numeric(g, h, tmax, nt, n_sites):
    """Propagate the truncated chain exactly (matrix exponential) and return t, P0(t)."""
    n = np.arange(n_sites)
    b = ALPHA * np.sqrt(n[1:] * (n[1:] + 2 * h - 1))
    a = g * (h + n)
    H = sp.diags([b, a, b], [-1, 0, 1], format="csr", dtype=complex)
    psi0 = np.zeros(n_sites, dtype=complex)
    psi0[0] = 1.0
    phi = expm_multiply(-1j * H, psi0, start=0.0, stop=tmax, num=nt, endpoint=True)
    edge = np.max(np.abs(phi[:, -20:]) ** 2)  # truncation check: occupation of the last sites
    return np.linspace(0.0, tmax, nt), np.abs(phi[:, 0]) ** 2, edge


def simulate(gammas_b, gammas_c, h=0.5):
    """Numerical points for panels (b) and (c)."""
    pts_b = {}
    for g in gammas_b:
        n_sites = 1500 if c_par(g) < 6 else 6000      # larger chain where the walker spreads farther
        t, P0, edge = survival_numeric(g, h, 3.0 / omega(g), 13, n_sites)
        x = omega(g) * t[1:]
        ratio = (-np.log(P0[1:]) / t[1:]) / (4 * h * omega(g))
        err = np.max(np.abs(ratio - rate_ratio(x, g)))
        print(f"  (b) gamma/alpha = {g:4.2f}: max |numeric - closed form| = {err:.1e}, edge occupation {edge:.0e}")
        pts_b[g] = (x, ratio)

    pts_c = {}
    for g in gammas_c:
        t, P0, edge = survival_numeric(g, h, 1.6 / omega(g), 801, 1500)
        f = (-np.log(P0[1:]) / t[1:]) - 4 * h * omega(g)   # Gamma(tau) - Gamma0
        tt = t[1:]
        i = np.where(np.diff(np.sign(f)) > 0)[0][0]        # first sign change, linear interpolation
        crossing = tt[i] - f[i] * (tt[i + 1] - tt[i]) / (f[i + 1] - f[i])
        print(f"  (c) gamma/alpha = {g:4.2f}: tau* numeric = {crossing:.4f}, closed form = {tau_star(g):.4f}")
        pts_c[g] = crossing
    return pts_b, pts_c


# ----------------------------------------------------------------------------- plotting
def set_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "axes.titlelocation": "left", "legend.frameon": False,
        "savefig.dpi": 400, "savefig.bbox": "tight",
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def panel_letter(ax, letter):
    ax.text(-0.18, 1.02, letter, transform=ax.transAxes, fontsize=10,
            fontweight="bold", va="bottom", ha="left")


def make_figure(out, run_simulation=True):
    gammas_b = [0.0, 1.5, 1.8, 1.95]
    gammas_c = [1.76, 1.8, 1.85, 1.9, 1.95]
    pts_b, pts_c = simulate(gammas_b, gammas_c) if run_simulation else ({}, {})

    set_style()
    # Blues for gamma/alpha below sqrt(3) (Zeno only), oranges above (anti-Zeno possible).
    col = {0.0: "#6baed6", 1.5: "#08519c", 1.8: "#fd8d3c", 1.95: "#a63603"}
    fig, axs = plt.subplots(1, 3, figsize=(8.1, 2.8), gridspec_kw=dict(wspace=0.6))

    # (a) instantaneous decay rate
    ax = axs[0]
    x = np.linspace(1e-4, 3, 800)
    y0, y18 = inst_ratio(x, 0.0), inst_ratio(x, 1.8)
    ax.fill_between(x, y18, 1, where=y18 < 1, color="0.55", alpha=0.35, lw=0)
    ax.fill_between(x, y18, 1, where=y18 > 1, color=col[1.8], alpha=0.35, lw=0)
    ax.plot(x, y0, color=col[0.0], lw=1.8, zorder=3)
    ax.plot(x, y18, color=col[1.8], lw=1.8, zorder=3)
    ax.axhline(1, color="0.35", lw=0.8, ls="--", zorder=1)
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 1.55)
    ax.set_xlabel(r"time, $\Omega t$")
    ax.set_ylabel(r"outflow rate, $\gamma(t)/\Gamma_0$")
    ax.set_title("Outflow starts from rest;\nan uphill road overshoots")
    ax.annotate("inertial deficit", xy=(0.12, 0.78), xytext=(0.95, 0.22), fontsize=7, color="0.3",
                arrowprops=dict(arrowstyle="-", color="0.45", lw=0.6))
    ax.text(0.75, 1.36, "early surplus", fontsize=7, color="#c05a10")
    ax.text(2.95, 1.12, r"$\gamma/\alpha = 1.8$", fontsize=8, color="#c05a10", ha="right")
    ax.text(2.95, 0.84, r"$\gamma/\alpha = 0$", fontsize=8, color="#3d85b8", ha="right")
    panel_letter(ax, "a")

    # (b) effective rate under repeated checks
    ax = axs[1]
    x = np.linspace(1e-3, 3, 800)
    for g in gammas_b:
        ax.plot(x, rate_ratio(x, g), color=col[g], lw=1.8, zorder=3)
        if g in pts_b:
            xn, rn = pts_b[g]
            keep = rn < 2.0
            ax.plot(xn[keep], rn[keep], ls="none", marker="o", ms=3.2, mfc="white",
                    mec=col[g], mew=0.9, zorder=4)
    ax.axhline(1, color="0.35", lw=0.8, ls="--", zorder=1)
    ax.set_xlim(0, 3.0)
    ax.set_ylim(0, 2.0)
    ax.set_xlabel(r"check interval, $\Omega\tau$")
    ax.set_ylabel(r"rate with checks, $\Gamma(\tau)/\Gamma_0$")
    ax.set_title("Watching speeds decay\n" + r"only above $\gamma/\alpha = \sqrt{3}$")
    for g, txt, dy in [(1.95, "1.95", 0), (1.8, "1.8", 0.03), (1.5, "1.5", -0.03), (0.0, "0", 0)]:
        ax.text(3.08, rate_ratio(3.0, g) + dy, txt, color=col[g] if g else "#3d85b8",
                fontsize=8, va="center", ha="left", clip_on=False)
    ax.text(3.08, 1.55, r"$\gamma/\alpha$", fontsize=8, color="0.2", va="center", ha="left", clip_on=False)
    ax.text(1.05, 1.82, "faster than unwatched", fontsize=7, color="0.3")
    ax.text(1.35, 0.30, "slower than unwatched", fontsize=7, color="0.3")
    if pts_b:
        ax.plot([], [], ls="none", marker="o", ms=3.2, mfc="white", mec="0.3", label="chain simulation")
        ax.legend(loc="lower right", bbox_to_anchor=(1.02, -0.02), handletextpad=0.1, borderaxespad=0.2)
    panel_letter(ax, "b")

    # (c) Zeno / anti-Zeno regions
    ax = axs[2]
    xlo, xhi, ybot, ytop = 1.6, 2.0, 0.1, 30
    gg = np.linspace(np.sqrt(3) + 1e-5, 2 - 1e-5, 800)
    boundary = np.clip(tau_star(gg), ybot, ytop)
    ax.fill_between([xlo, xhi], ybot, ytop, color=col[0.0], alpha=0.22, lw=0)
    ax.fill_between(gg, boundary, ytop, color=col[1.8], alpha=0.45, lw=0)
    ax.plot(gg, boundary, color="black", lw=1.2, zorder=3)
    ax.axvline(np.sqrt(3), color="0.35", lw=0.8, ls="--")
    if pts_c:
        ax.plot(gammas_c, [pts_c[g] for g in gammas_c], ls="none", marker="s", ms=3.6, mfc="white",
                mec="black", mew=0.8, label="simulation", zorder=4)
        ax.legend(loc="lower right", bbox_to_anchor=(0.92, 0.0), handletextpad=0.1, borderaxespad=0.3)
    ax.set_yscale("log")
    ax.set_ylim(ybot, ytop)
    ax.set_xlim(xlo, xhi)
    ax.set_yticks([0.1, 1, 10])
    ax.set_yticklabels(["0.1", "1", "10"])
    ax.set_xticks([1.6, np.sqrt(3), 1.8, 1.9, 2.0])
    ax.set_xticklabels(["1.6", "√3", "1.8", "1.9", "2"])
    ax.set_xlabel(r"detuning / gain, $\gamma/\alpha$")
    ax.set_ylabel(r"check interval, $\alpha\tau$")
    ax.set_title("The crossover has a closed\n" + r"form, the same for every $h$")
    ax.text(1.605, 0.45, "watching\nslows\ndecay", fontsize=7, color="#08519c")
    ax.text(1.895, 9, "watching\nspeeds\ndecay", fontsize=7, color="#7a2a02", ha="center")
    panel_letter(ax, "c")

    fig.savefig(out)
    plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reproduce Fig. 1 (Zeno/anti-Zeno on the SL(2,R) Krylov chain).")
    parser.add_argument("-o", "--output", default="zeno_krylov_figure.png", help="output file (png, pdf, svg, ...)")
    parser.add_argument("--skip-simulation", action="store_true",
                        help="draw the closed forms only, without the numerical check points")
    args = parser.parse_args()
    make_figure(args.output, run_simulation=not args.skip_simulation)
