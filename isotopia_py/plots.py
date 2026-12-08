"""Figures of a finished run (not in ISOTOPIA 2.23).

All figures start from the State that ``run`` leaves behind: the same beam, target,
reaction rates and, with double hitting (the default), the same network of hit
nuclides. Inventories are solved again with the matrix solver on a fine time grid
(``irradiation.irradiate``), so curves are smooth and the irradiation time can be
scanned without new ISOTOPIA runs.

* ``plot_mass_vs_irradiation_time``: grams of the desired isotope (DI) during an
  irradiation much longer than the run's, with its net production rate. The DI grows
  while production beats decay (and burnup); if it ever peaks, irradiating longer is a
  net loss. Without a peak it saturates, and the time to 99 % of saturation is given.
* ``plot_activity``: activity of the DI, the largest contributors and the total, over
  the run's own irradiation and cooling.
* ``plot_layers``: the stack along the beam (layers and target), with thicknesses and
  the mean beam energy entering and leaving each.
* ``plot_decay_tree``: the beam reactions and decays that lead from the target to the
  DI, and the DI's own decay chain, as a branching tree.

Single-isotope targets only: for a natural target the State holds only the last isotope.
Uses matplotlib with the non-interactive Agg backend; each function writes a PNG.
"""
from __future__ import annotations

import dataclasses
import math
import os
from collections import deque

import numpy as np

from .constants import AVOGADRO, PARA, PARMASS, PARSYM, PARZ, nuc
from .decaylib import OUTSIDE, Nuclide, label
from .fortran import endf_float
from .irradiation import Irradiation, irradiate
from .matrix import Reactions

HOUR, DAY, YEAR = 3600.0, 86400.0, 365.25 * 86400.0


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


# ----------------------------------------------------------------------------
# The network of a run
# ----------------------------------------------------------------------------

@dataclasses.dataclass
class Network:
    """Target irradiation, beam reactions of every hit nuclide, and the decay library."""
    irr: Irradiation
    reactions: dict[Nuclide, Reactions]
    library: object


def network(st) -> Network:
    """Reactions of the run: every hit nuclide with double hitting, else the target only."""
    from .kinetics import run_decay_library
    if st.flagnatural:
        raise ValueError("figures need a single-isotope target; the State of a natural target"
                         " holds only its last isotope")
    library = run_decay_library(st)
    irr = Irradiation.from_state(st)
    if st.flaghits and not (st.hits_report or {}).get("error"):
        from .daughters import hit_reactions, port_window
        reactions, _ = hit_reactions(st, irr, port_window(st), library)
    else:
        reactions = {irr.target: Reactions(irr.burnup, irr.rates)}
    return Network(irr, reactions, library)


def inventory(net: Network, times, t_irr: float | None = None, t_cool: float | None = None):
    """Atoms of every nuclide at ``times`` [s] for an irradiation of ``t_irr`` [s]."""
    irr = dataclasses.replace(net.irr, t_irr=net.irr.t_irr if t_irr is None else t_irr,
                              t_cool=net.irr.t_cool if t_cool is None else t_cool)
    return irradiate(irr, times, net.library, "warn", reactions=net.reactions)


def molar_mass(st, Z: int, A: int) -> float:
    """Molar mass [g/mol] of (Z, A): AWR x neutron mass from the MF1/MT451 record of files/decay."""
    za = 1000 * Z + A
    path = os.path.join(st.decaypath or st.path + "files/decay/", f"z{Z:03d}")
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line[71:80] == "1451    1" and round(endf_float(line[0:11])) == za:
                return endf_float(line[11:22]) * float(PARMASS[1])
    raise LookupError(f"no atomic mass (AWR) for {label((Z, A, 0))} in {path}")


def _half_life(net: Network, n: Nuclide) -> float | None:
    d = net.library.get(n)
    return None if d is None else d.half_life


def _time_unit(t_max: float) -> tuple[str, float]:
    for name, scale in (("y", YEAR), ("d", DAY), ("h", HOUR)):
        if t_max >= 3 * scale:
            return name, scale
    return "min", 60.0


def _duration(t: float) -> str:
    """Readable time, e.g. '12.7 h', '3.20 d'."""
    if math.isinf(t):
        return "stable"
    for name, scale in (("y", YEAR), ("d", DAY), ("h", HOUR), ("min", 60.0)):
        if t >= scale:
            return f"{t / scale:.3g} {name}"
    return f"{t:.3g} s"


def _route(st, di: Nuclide) -> str:
    target = f"{nuc(st.Ztarget).strip()}-{st.Atarget}"
    return f"{target}({PARSYM[st.k0]},x){_name(di)}"


def _name(n: Nuclide) -> str:
    z, a, i = n
    return f"{nuc(z).strip()}-{a}" + ("" if i == 0 else "m" if i == 1 else f"m{i}")


def _di_atoms(inv, di: Nuclide) -> np.ndarray:
    """Atoms of the DI; a ground-state key also collects a nuclide without isomers."""
    return np.asarray(inv[di], dtype=float)


# ----------------------------------------------------------------------------
# 1. Mass of the DI versus irradiation time
# ----------------------------------------------------------------------------

def optimal_irradiation(st, di: Nuclide, t_max: float | None = None, n: int = 800,
                        net: Network | None = None) -> dict:
    """DI mass during one long irradiation, and where its net production stops.

    During irradiation dN/dt = production - decay - burnup. The target burns up, so the
    production of the DI falls slowly and the DI peaks: past the peak, more beam time is a
    net loss. For a product made directly the peak is at
        t_peak = ln(lambda / R_T) / (lambda - R_T)
    (R_T: burnup rate of the target, lambda: decay constant of the DI). With accelerator
    beams R_T is tiny, so the peak lies many half-lives out and is very flat; the time to
    reach 99 % of the peak mass is then the practical optimum.

    Parameters
    ----------
    st : State
        A finished single-isotope run.
    di : Nuclide
        Desired isotope (Z, A, I).
    t_max : float, optional
        Longest irradiation [s]. Default: 1.5 x the estimated t_peak, at least 10 DI
        half-lives and the run's Tirrad, at most 20 years; 10 x Tirrad for a stable DI.

    Returns
    -------
    dict
        times [s], grams, rate [g/s], net_loss (the peak lies inside the scan), t_peak [s]
        or None, m_peak [g] (largest mass in the scan), loss_at_end (fraction of m_peak lost
        by t_max), t_99 [s] (first time at 99 % of m_peak), t_peak_estimate [s] or None,
        t_run [s] and m_run [g] (the run's own Tirrad), half_life [s] or None.
    """
    net = net or network(st)
    half = _half_life(net, di)
    t_run = float(st.Tir)
    d = net.library.get(di)
    lam, R_T = (d.lam if d else 0.0), net.irr.burnup
    # A DI also fed by decay (e.g. Tc-99m from Mo-99) follows its slowest feeder: the scan
    # and the peak estimate use the smallest decay constant among the DI and the beam
    # products that decay into it
    produced = {p for rx in net.reactions.values() for p in rx.products}
    lams = [lam] + [net.library.get(p).lam for p in produced
                    if net.library.get(p) and net.library.get(p).lam > 0
                    and any(m.daughter == di for m in net.library.get(p).modes)]
    lam_slow = min((x for x in lams if x > 0), default=0.0)
    t_est = (math.log(lam_slow / R_T) / (lam_slow - R_T)
             if lam_slow > 0 and R_T > 0 and lam_slow != R_T else None)
    if t_max is None:
        if not lam_slow:
            t_max = 10.0 * t_run
        else:
            t_max = min(max(1.5 * (t_est or 0.0), 10.0 * math.log(2) / lam_slow, t_run), 20 * YEAR)
    times = np.linspace(0.0, t_max, n + 1)
    inv = inventory(net, times, t_irr=t_max, t_cool=0.0)
    grams = _di_atoms(inv, di) * molar_mass(st, di[0], di[1]) / float(AVOGADRO)
    rate = np.gradient(grams, times)
    k = int(np.argmax(grams))
    m_max = float(grams[k])
    net_loss = k < len(times) - 1 and grams[-1] < m_max
    t_99 = float(times[int(np.argmax(grams >= 0.99 * m_max))]) if m_max > 0 else math.nan
    m_run = float(np.interp(t_run, times, grams))
    return {"times": times, "grams": grams, "rate": rate, "net_loss": net_loss,
            "t_peak": float(times[k]) if net_loss else None, "m_peak": m_max,
            "loss_at_end": 1.0 - float(grams[-1]) / m_max if m_max > 0 else 0.0,
            "t_99": t_99, "t_peak_estimate": t_est, "t_run": t_run, "m_run": m_run,
            "half_life": half}


def plot_mass_vs_irradiation_time(st, di: Nuclide, path: str, t_max: float | None = None,
                                  net: Network | None = None) -> dict:
    """Figure of ``optimal_irradiation``: DI grams (left) and net production rate (right)."""
    plt = _plt()
    res = optimal_irradiation(st, di, t_max, net=net)
    unit, scale = _time_unit(res["times"][-1])
    t = res["times"] / scale
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(t, res["grams"], color="#1f5fa8", lw=2.2, label=f"{_name(di)} mass")
    ax.set_xlabel(f"irradiation time [{unit}]")
    ax.set_ylabel(f"{_name(di)} at end of irradiation [g]")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))
    ax2 = ax.twinx()
    ax2.plot(t, res["rate"] * HOUR, color="#c0392b", lw=1.2, ls="--", label="net production rate")
    ax2.axhline(0.0, color="#c0392b", lw=0.6, alpha=0.5)
    ax2.set_ylabel("net production rate [g/h]", color="#c0392b")
    ax2.tick_params(axis="y", colors="#c0392b")
    ax2.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))
    ax.axvline(res["t_run"] / scale, color="0.4", ls=":", lw=1.2)
    ax.annotate(f"run's Tirrad\n{_duration(res['t_run'])}: {res['m_run']:.3e} g",
                (res["t_run"] / scale, res["m_run"]), xytext=(8, -36), textcoords="offset points",
                fontsize=8.5, color="0.25")
    ax.axvline(res["t_99"] / scale, color="#27774a", lw=1.2)
    what = "peak" if res["net_loss"] else "largest mass"
    ax.annotate(f"99 % of {what} at {_duration(res['t_99'])}", (res["t_99"] / scale, 0.99 * res["m_peak"]),
                xytext=(6, -30), textcoords="offset points", ha="left", fontsize=9, color="#27774a")
    if res["net_loss"]:
        ax.axvline(res["t_peak"] / scale, color="#c0392b", lw=1.2)
        ax.annotate(f"peak at {_duration(res['t_peak'])}: {res['m_peak']:.3e} g\n"
                    f"net loss after (-{res['loss_at_end']:.2g} by {_duration(res['times'][-1])})",
                    (res["t_peak"] / scale, res["m_peak"]), xytext=(-10, -62), ha="right",
                    textcoords="offset points", fontsize=9, color="#c0392b")
        verdict = (f"peak (net loss after) at {_duration(res['t_peak'])}; "
                   f"99 % of peak at {_duration(res['t_99'])}")
    else:
        verdict = (f"no peak within {_duration(res['times'][-1])}, still growing; "
                   f"99 % of largest mass at {_duration(res['t_99'])}")
    hl = res["half_life"]
    ax.set_title(f"{_route(st, di)}: mass vs irradiation time\n"
                 f"half-life {_duration(hl) if hl is not None else 'unknown'};  {verdict}", fontsize=10.5)
    lines = ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    ax.legend(lines, [h.get_label() for h in lines], loc="center right", fontsize=9)
    ax.set_xlim(0, t[-1])
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    res["verdict"] = verdict
    return res


# ----------------------------------------------------------------------------
# 2. Activity versus time
# ----------------------------------------------------------------------------

def plot_activity(st, di: Nuclide, path: str, n_top: int = 6, net: Network | None = None) -> dict:
    """Activity [Bq] of the DI, the ``n_top`` largest other contributors and the total,
    over the run's own irradiation and cooling."""
    plt = _plt()
    net = net or network(st)
    t_end = float(st.Tir) + float(st.Tco)
    times = np.linspace(0.0, t_end, 600)
    times = np.union1d(times, [float(st.Tir)])
    inv = inventory(net, times)
    nodes = [n for n in inv.nuclides if n != OUTSIDE]
    act = {n: inv.activity(n) for n in nodes}
    total = sum(act.values())
    others = sorted((n for n in nodes if n != di), key=lambda n: -act[n].max())[:n_top]
    unit, scale = _time_unit(t_end)
    t = times / scale
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(t, total, color="black", lw=2.2, label="total")
    ax.plot(t, act.get(di, np.zeros_like(times)), color="#1f5fa8", lw=2.4, label=f"{_name(di)} (DI)")
    cmap = plt.get_cmap("tab10")
    for k, n in enumerate(others):
        ax.plot(t, act[n], lw=1.2, color=cmap((k + 2) % 10), label=_name(n))
    ax.axvline(float(st.Tir) / scale, color="0.4", ls=":", lw=1.2)
    ax.text(float(st.Tir) / scale, 1.0, " end of irradiation", transform=ax.get_xaxis_transform(),
            va="top", fontsize=8.5, color="0.3")
    ax.set_yscale("log")
    peak = total.max()
    if peak > 0:
        ax.set_ylim(peak * 1e-8, peak * 3)
    ax.set_xlim(0, t[-1])
    ax.set_xlabel(f"time from start of irradiation [{unit}]")
    ax.set_ylabel("activity [Bq]")
    ax.set_title(f"{_route(st, di)}: activity, {_duration(float(st.Tir))} irradiation +"
                 f" {_duration(float(st.Tco))} cooling", fontsize=10.5)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=8.5, ncol=2, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    i_eoi = int(np.searchsorted(times, float(st.Tir)))
    return {"times": times, "total": total, "di": act.get(di), "eoi_total_Bq": float(total[i_eoi]),
            "eoi_di_Bq": float(act[di][i_eoi]) if di in act else 0.0, "top": others}


# ----------------------------------------------------------------------------
# 3. Geometry of the layers
# ----------------------------------------------------------------------------

def _thickness_text(cm: float) -> str:
    return f"{cm * 1e4:.3g} µm" if cm < 0.1 else f"{cm * 10:.3g} mm"


def plot_layers(st, path: str) -> list[dict]:
    """The stack along the beam: each layer and the target, drawn to a compressed scale
    (width ~ thickness^0.5 so thin windows stay visible), with real thicknesses. Red arrows
    give the mean beam energy going in at the front and, if the beam gets through, coming
    out at the back; where it stops, a dashed red line marks the depth."""
    from matplotlib.patches import FancyArrow, Rectangle
    plt = _plt()
    target_cm = float(st.thickness) if st.thickness_given else float(st.Leff)
    stack = []
    for layer in sorted(st.layers, key=lambda la: la.number):
        stack.append({"name": layer.material, "number": layer.number, "cm": layer.thickness,
                      "E_in": layer.E_in, "E_out": layer.E_out, "reached": layer.reached,
                      "reach": layer.reach, "target": False})
    tgt = {"name": f"{nuc(st.Ztarget).strip()}-{st.Atarget}" if st.Atarget else nuc(st.Ztarget).strip(),
           "number": st.target_layer, "cm": target_cm, "E_in": float(st.Ebeam),
           "E_out": 0.0 if st.beam_stops else float(st.Eback), "reached": True,
           "reach": float(st.Leff) if st.beam_stops else 0.0, "target": True}
    stack.insert(next((k for k, s in enumerate(stack) if s["number"] > st.target_layer), len(stack)), tgt)
    widths = [max(s["cm"], 1e-6) ** 0.5 for s in stack]
    total = sum(widths)
    widths = [w / total * 8.0 for w in widths]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = 1.6
    colors = {"target": "#e8b84a", "layer": "#9fb7cf", "dark": "#d5d5d5"}
    e0 = float(st.Ebeam_incident) if st.layers else float(st.Ebeam)
    ax.add_patch(FancyArrow(0.1, 0.0, 1.35, 0.0, width=0.16, head_width=0.42, head_length=0.3,
                            length_includes_head=True, color="#c0392b"))
    ax.text(0.75, 0.42, f"{PROJECTILE_SYMBOL[PARSYM[st.k0]]} beam\n{e0:.3g} MeV\n{float(st.Ibeam) * 1e3:.3g} mA",
            ha="center", va="bottom", fontsize=9)
    for s, w in zip(stack, widths):
        color = colors["target"] if s["target"] else colors["layer"] if s["reached"] else colors["dark"]
        ax.add_patch(Rectangle((x, -1.0), w, 2.0, facecolor=color, edgecolor="black", lw=1.2))
        title = f"TARGET\n{s['name']}" if s["target"] else f"layer {s['number']}\n{s['name']}"
        ax.text(x + w / 2, 1.12, title, ha="center", va="bottom", fontsize=9,
                fontweight="bold" if s["target"] else "normal")
        ax.text(x + w / 2, 0.0, _thickness_text(s["cm"]), ha="center", va="center", fontsize=8.5,
                rotation=90 if w < 0.7 else 0)
        if s["reached"] and s["E_out"] == 0.0 and s["cm"] > 0:
            xs = x + w * min(s["reach"] / s["cm"], 1.0)
            ax.plot([xs, xs], [-1.0, 1.0], color="#c0392b", lw=1.6, ls="--")
            ax.text(xs, -1.08, f"beam stops\n{_thickness_text(s['reach'])} in", ha="center",
                    va="top", fontsize=8.5, color="#c0392b")
        x += w
    # The beam leaving the back of the stack, if it gets through
    last = stack[-1]
    if last["reached"] and last["E_out"] > 0.0:
        ax.add_patch(FancyArrow(x + 0.15, 0.0, 1.35, 0.0, width=0.16, head_width=0.42,
                                head_length=0.3, length_includes_head=True, color="#c0392b"))
        ax.text(x + 0.8, 0.42, f"{PROJECTILE_SYMBOL[PARSYM[st.k0]]} out\n{last['E_out']:.3g} MeV", ha="center",
                va="bottom", fontsize=9)
        x += 1.6
    ax.set_xlim(0, x + 0.3)
    ax.set_ylim(-2.0, 2.0)
    ax.axis("off")
    ax.set_title("Target stack along the beam (energies are mean beam energies)", fontsize=10)
    fig.text(0.5, 0.04,
             "Drawing only: box widths are proportional to the square root of each thickness, so the\n"
             "thin target stays visible next to thick housing layers. Real thicknesses are written in the "
             "boxes;\nthe calculation always uses the real thicknesses.",
             ha="center", va="bottom", fontsize=8.5, style="italic", color="0.3")
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return stack


# ----------------------------------------------------------------------------
# 4. Decay chains: target -> ... -> DI -> ...
# ----------------------------------------------------------------------------

# Symbols on the tree: projectiles and decay modes (decaylib's names: b-, ec/b+, IT, a, ...)
PROJECTILE_SYMBOL = {"g": "γ", "n": "n", "p": "p", "d": "d", "t": "t", "h": "³He", "a": "α"}
DECAY_SYMBOL = {"b-": "β⁻", "ec/b+": "EC/β⁺", "IT": "IT", "a": "α", "n": "n", "SF": "SF", "p": "p"}

# Total hazard (hazard.nuclide product_score: radiological per decay combined with the
# element's chemical score, 0-10, classes of the team workbook): nuclides at High or above
# get a coloured outline by class; ☢ marks radioactive ones, ⚠ stable (chemical) ones
HOT_CLASSES = ((9.0, "Severe", "#7b0d1e"), (8.0, "Very high", "#d62728"), (6.5, "High", "#ff8c00"))


def _decay_symbol(name: str) -> str:
    """'b-' -> 'β⁻', 'b-,n' -> 'β⁻,n' (beta-delayed neutron), 'a' -> 'α'."""
    return ",".join(DECAY_SYMBOL.get(part, part) for part in name.split(","))


def _hot(score: float | None):
    """(class name, colour) for a total hazard score at High or above, else None."""
    if score is None:
        return None
    return next(((name, color) for lo, name, color in HOT_CLASSES if score >= lo), None)


def _ejectile(st, hitter: Nuclide, product: Nuclide) -> str:
    """Emitted particles as protons and neutrons, e.g. (d,2n), (p,pn), (α,x) if unclear."""
    proj = PROJECTILE_SYMBOL[PARSYM[st.k0]]
    z = hitter[0] + PARZ[st.k0] - product[0]
    a = hitter[1] + PARA[st.k0] - product[1]
    if z < 0 or a < z:
        return f"({proj},x)"
    if a == 0:
        return f"({proj},γ)"
    parts = [f"{'' if z == 1 else z}p" if z else "", f"{'' if a - z == 1 else a - z}n" if a - z else ""]
    return f"({proj},{''.join(parts)})"


# Decays slower than this [s] (about 3e8 years, e.g. double beta decay) are not followed
# on the paths to the DI
STABLE_FOR_PLOTS = 1e16
# The DI's own decay chain ends at a nuclide living longer than this [s]: it is treated as
# stable there (its half-life is still written on the tree)
DECAY_CHAIN_END = 86400.0
# Half-lives are written on the tree only below this [s] (10 000 years)
SHOW_HALF_LIFE_BELOW = 1e4 * YEAR


def decay_tree(st, di: Nuclide, net: Network | None = None, rel_floor: float = 1e-3,
               max_nodes: int = 30) -> dict:
    """Nodes and edges of the paths from the target to the DI, and the DI's decay chain.

    Edges are beam reactions (rate per atom [s^-1]) and decays (branching ratio). Every
    edge carries a flow during the run: atoms moved from its start to its end (beam
    reactions during irradiation, decays throughout). An edge into a nuclide is kept if its
    flow is at least ``rel_floor`` of everything that nuclide receives; the tree is the set
    of nuclides on kept paths from the target to the DI (at most ``max_nodes``, by flow),
    so minor side paths do not hide the main ones. The DI's own decay chain is followed
    until a nuclide is stable or lives longer than ``DECAY_CHAIN_END`` (one day), which
    is treated as stable; the DI's decays are always drawn.
    """
    net = net or network(st)
    target = net.irr.target
    edges: dict[Nuclide, list[tuple[Nuclide, str, float, str]]] = {}
    for h, rx in net.reactions.items():
        for p, r in rx.products.items():
            if p != OUTSIDE and r > 0 and p != h:
                edges.setdefault(h, []).append((p, "beam", r, _ejectile(st, h, p)))

    def decays(n):
        d = net.library.get(n)
        if d is None or d.half_life > STABLE_FOR_PLOTS:
            return []
        return [(m.daughter, "decay", m.branching, _decay_symbol(m.name)) for m in d.modes
                if m.daughter is not None and m.branching > 0]

    # Forward from the target (beam + decay), backward to the DI
    fwd, queue = {target}, deque([target])
    while queue:
        n = queue.popleft()
        for m, *_ in edges.get(n, []) + decays(n):
            if m not in fwd:
                fwd.add(m)
                queue.append(m)
    parents: dict[Nuclide, set] = {}
    for n in fwd:
        for m, *_ in edges.get(n, []) + decays(n):
            parents.setdefault(m, set()).add(n)
    up, queue = {di}, deque([di])
    while queue:
        n = queue.popleft()
        for p in parents.get(n, ()):
            if p not in up and p in fwd:
                up.add(p)
                queue.append(p)
    # Flow along each edge between upstream nuclides during the run [atoms]
    t_irr, t_end = float(st.Tir), float(st.Tir) + float(st.Tco)
    times = np.union1d(np.linspace(0.0, t_end, 400), [t_irr])
    inv = inventory(net, times)
    on = times <= t_irr
    integral = {n: (float(np.trapezoid(inv[n][on], times[on])), float(np.trapezoid(inv[n], times)))
                for n in up}
    flows = []
    for n in up:
        lam = net.library.get(n).lam if net.library.get(n) else 0.0
        for m, kind, value, _ in edges.get(n, []) + decays(n):
            if m in up:
                flow = integral[n][0] * value if kind == "beam" else integral[n][1] * lam * value
                flows.append((n, m, flow))
    inflow: dict[Nuclide, float] = {}
    for _, m, flow in flows:
        inflow[m] = inflow.get(m, 0.0) + flow
    strong = [(n, m, f) for n, m, f in flows if f > 0 and f >= rel_floor * inflow[m]]
    # Nuclides on strong paths: reach the DI backwards, and the target forwards
    back = {}
    for n, m, _ in strong:
        back.setdefault(m, []).append(n)
    keep, queue = {di}, deque([di])
    while queue:
        n = queue.popleft()
        if n == target:
            continue                      # a way back to the target is not a route to the DI
        for p in back.get(n, []):
            if p not in keep:
                keep.add(p)
                queue.append(p)
    fwd_strong = {}
    for n, m, _ in strong:
        if n in keep and m in keep:
            fwd_strong.setdefault(n, []).append(m)
    reach, queue = {target}, deque([target])
    while queue:
        n = queue.popleft()
        for m in fwd_strong.get(n, []):
            if m not in reach:
                reach.add(m)
                queue.append(m)
    keep &= reach
    keep |= {target, di}
    peak = {n: max((f for a, b, f in strong if b == n), default=0.0) for n in keep}
    if len(keep) > max_nodes:
        ranked = sorted(keep - {target, di}, key=lambda n: -peak[n])[:max_nodes - 2]
        keep = set(ranked) | {target, di}
    strong_pairs = {(n, m) for n, m, _ in strong}
    # The DI's own decay chain, down to stable nuclides or ones living longer than a day
    down, queue = [], deque([di])
    seen, chain = {di}, set()             # chain: nuclides whose decays are followed
    while queue:
        n = queue.popleft()
        hl = _half_life(net, n)
        if n != di and (hl is None or hl > DECAY_CHAIN_END):
            continue                      # treated as stable: the chain ends here
        chain.add(n)
        for m, *_ in decays(n):
            if m not in seen:
                seen.add(m)
                down.append(m)
                queue.append(m)
    # A decay can lead back upstream (e.g. Cu-64 -> Ni-64, the target, by EC): such a
    # nuclide keeps its upstream place and only gets the decay arrow.
    down = [n for n in down if n not in keep]
    nodes = keep | set(down)
    edge_list = []
    for n in nodes:
        for m, kind, value, text in edges.get(n, []) + decays(n):
            if m not in nodes:
                continue
            if n in keep and m in keep and (n, m) not in strong_pairs:
                continue                  # upstream: only the edges that matter
            if kind == "beam" and not (n in keep and m in keep):
                continue                  # beam reactions only along the paths to the DI
            if kind == "decay" and n in down and n not in chain:
                continue                  # treated as stable: its decays are not drawn
            edge_list.append((n, m, kind, value, text))
    # Depth: longest number of steps from the target, ignoring edges that close a loop
    # (e.g. Cu-64 -> Ni-64), so every other arrow points to a later column
    adj = {}
    for a, b, *_ in edge_list:
        adj.setdefault(a, []).append(b)
    order, back, state = [], set(), {}

    def visit(n):
        state[n] = 1
        for m in adj.get(n, []):
            if state.get(m) == 1:
                back.add((n, m))
            elif m not in state:
                visit(m)
        state[n] = 2
        order.append(n)

    visit(target)
    depth = {target: 0}
    for n in reversed(order):               # topological order of the loop-free graph
        for m in adj.get(n, []):
            if (n, m) not in back and n in depth:
                depth[m] = max(depth.get(m, 0), depth[n] + 1)
    nodes = {n for n in nodes if n in depth}
    edge_list = [e for e in edge_list if e[0] in nodes and e[1] in nodes]
    return {"nodes": nodes, "edges": edge_list, "depth": depth, "target": target, "di": di,
            "downstream": [n for n in down if n in nodes], "peak": peak,
            "half_life": {n: _half_life(net, n) for n in nodes},
            "hazard": {n: _hazard_score(n) for n in nodes},
            "radioactive": {n: _radioactive(n) for n in nodes}}


def _hazard_score(n: Nuclide) -> float | None:
    """Total hazard (0-10) from hazard.nuclide: the radiological score per decay combined with
    the element's chemical score (team workbook rule); None if the data are missing."""
    from . import hazard
    try:
        return hazard.nuclide(n[0], n[1], n[2]).product_score
    except (OSError, KeyError):
        return None


def _radioactive(n: Nuclide) -> bool:
    """True if the nuclide has a radiological score above 0 (radioactive in JEFF-3.1.1)."""
    from . import hazard
    try:
        return hazard.nuclide(n[0], n[1], n[2]).radiological_score > 0
    except (OSError, KeyError):
        return False


def _clearance(pos: dict, a: Nuclide, b: Nuclide, rad: float) -> float:
    """How far an arc3 curve from a to b stays from the other boxes, in box half-sizes
    (>= 1: it misses them all). The curve is the quadratic Bezier matplotlib draws, with
    control point mid + rad * (dy, -dx)."""
    (x0, y0), (x1, y1) = pos[a], pos[b]
    cx, cy = (x0 + x1) / 2 + rad * (y1 - y0), (y0 + y1) / 2 - rad * (x1 - x0)
    t = np.linspace(0.08, 0.92, 60)
    px = (1 - t) ** 2 * x0 + 2 * (1 - t) * t * cx + t ** 2 * x1
    py = (1 - t) ** 2 * y0 + 2 * (1 - t) * t * cy + t ** 2 * y1
    worst = math.inf
    for n, (x, y) in pos.items():
        if n not in (a, b):
            worst = min(worst, float(np.min(np.maximum(np.abs(px - x) / 0.95, np.abs(py - y) / 0.55))))
    return worst


def _tree_layout(tree: dict) -> dict:
    """Box centres: columns are steps from the target, nuclides sorted by Z within a column."""
    cols: dict[int, list] = {}
    for n in tree["nodes"]:
        cols.setdefault(tree["depth"][n], []).append(n)
    for c in cols.values():
        c.sort(key=lambda n: (-n[0], n[1], n[2]))
    pos = {}
    for d, c in cols.items():
        for k, n in enumerate(c):
            pos[n] = (d * 3.0, 1.7 * ((len(c) - 1) / 2.0 - k))
    return pos


# Box scaling by amount: the font size (and with it the box, whose padding and corner
# rounding are fixed relative to the font, so every box has the same rounded shape) runs
# from SCALE_FONT[0] to SCALE_FONT[1] over this many decades below the most abundant product
SCALE_FONT = (7.5, 14.0)
SCALE_DECADES = 6
BOX_STYLE = "round,pad=0.5,rounding_size=0.8"


def _scale_font(atoms: float, ref: float) -> float:
    """Font size for ``atoms`` on a log scale relative to ``ref`` (the largest product)."""
    if atoms <= 0 or ref <= 0:
        return SCALE_FONT[0]
    s = min(max(math.log10(atoms / ref), -SCALE_DECADES), 0.0)
    return SCALE_FONT[0] + (SCALE_FONT[1] - SCALE_FONT[0]) * (1.0 + s / SCALE_DECADES)


def _tree_figsize(pos: dict, scaled: bool) -> tuple[float, float]:
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    ncols = round((max(xs) - min(xs)) / 3.0) + 1
    nrows = round((max(ys) - min(ys)) / 1.7) + 1
    grow = 1.45 if scaled else 1.0                  # room for the larger boxes
    return max(7, 2.4 * ncols * grow + 2), max(3.5, 1.6 * nrows * grow + 1.6)


def _draw_tree(st, di: Nuclide, tree: dict, pos: dict, atoms: dict | None = None,
               subtitle: str = "", ax=None):
    """Draw a decay tree on ``ax`` (a new figure if None) and return the figure.

    With ``atoms`` ({nuclide: atoms}) each product's font, and so its box, is scaled by
    its amount; the target keeps the normal size.
    """
    plt = _plt()
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    if ax is None:
        fig, ax = plt.subplots(figsize=_tree_figsize(pos, atoms is not None))
        own = True
    else:
        fig, own = ax.figure, False
    ref = max((v for n, v in (atoms or {}).items() if n != tree["target"]), default=0.0)
    boxes = {}
    for n, (x, y) in pos.items():
        hl = tree["half_life"].get(n)
        if hl is None:
            life = "no decay data"
        elif math.isinf(hl):
            life = "stable"
        else:
            life = f"t1/2 = {_duration(hl)}" if hl < SHOW_HALF_LIFE_BELOW else ""
        if n == tree["target"]:
            fc, title = "#d9d9d9", "target"
        elif n == di:
            fc, title = "#f4c542", "desired isotope"
        elif n in tree["downstream"]:
            fc = "#bfe3c6"
            title = ("(treated as stable)" if hl is not None and not math.isinf(hl)
                     and hl > DECAY_CHAIN_END else "")
        else:
            fc, title = "#cfe0f3", ""
        hot = _hot(tree["hazard"].get(n))
        mark = "☢" if tree.get("radioactive", {}).get(n) else "⚠"
        badge = f"{mark} {hot[0]} ({tree['hazard'][n]:.1f})" if hot else ""
        size, amount, alpha, ls = 10.0, "", 1.0, "-"
        if atoms is not None:
            N = float(atoms.get(n, 0.0))
            amount = f"{N:.2e} atoms" if N > 0 else "none yet"
            if n != tree["target"]:
                size = _scale_font(N, ref)
                if N <= 0:
                    alpha, ls = 0.45, "--"
        boxes[n] = ax.text(x, y, "\n".join(s for s in (_name(n), life, title, amount, badge) if s),
                           ha="center", va="center", fontsize=size, zorder=3,
                           fontweight="bold" if n in (di, tree["target"]) else "normal",
                           bbox=dict(boxstyle=BOX_STYLE, fc=fc, alpha=alpha, ls=ls,
                                     ec=hot[1] if hot else "black", lw=3.0 if hot else 1.0))
    pairs = {(a, b) for a, b, *_ in tree["edges"]}
    for a, b, kind, value, text in tree["edges"]:
        (x0, y0), (x1, y1) = pos[a], pos[b]
        beam = kind == "beam"
        color = "#1f5fa8" if beam else "#333333"
        # Curvature (arc3: rad > 0 bends right of the direction of travel). Opposite edges
        # between two nuclides bend to opposite sides; a beam reaction and a decay between
        # the same two bend apart; an edge that skips columns takes the least bent curve
        # that clears the boxes in between (beam reactions preferably above, decays below).
        # Each label sits on its own curve's midpoint; arrows are clipped to the boxes.
        span = round(abs(x1 - x0) / 3.0)
        both_kinds = any(e[0] == a and e[1] == b and e[2] != kind for e in tree["edges"])
        if (b, a) in pairs:
            rad = 0.25
        elif x0 == x1:
            rad = 0.45 if beam else -0.45
        elif both_kinds:
            rad = 0.2
        else:
            rad = 0.06
        if beam and (b, a) not in pairs and x1 > x0:
            rad = -abs(rad)              # rightward beam edges arch upward
        elif not beam and (b, a) not in pairs and x1 > x0:
            rad = abs(rad)               # rightward decays arch downward
        if span >= 2 and (b, a) not in pairs:
            prefer = -1.0 if beam else 1.0
            options = [0.0] + [s * r for r in (0.15, 0.3, 0.45, 0.6) for s in (prefer, -prefer)]
            rad = next((r for r in options if _clearance(pos, a, b, r) >= 1.0),
                       max(options, key=lambda r: _clearance(pos, a, b, r)))
        ax.annotate("", xy=(0.5, 0.5), xycoords=boxes[b], xytext=(0.5, 0.5), textcoords=boxes[a],
                    arrowprops=dict(arrowstyle="-|>,head_length=0.6,head_width=0.3",
                                    lw=1.8 if beam else 1.1, color=color, shrinkA=3, shrinkB=3,
                                    patchA=boxes[a].get_bbox_patch(), patchB=boxes[b].get_bbox_patch(),
                                    connectionstyle=f"arc3,rad={rad}"), zorder=2)
        dx, dy = x1 - x0, y1 - y0
        xm, ym = (x0 + x1) / 2 + 0.5 * rad * dy, (y0 + y1) / 2 - 0.5 * rad * dx
        lab = text if beam else f"{text} {value * 100:.3g}%"
        ax.text(xm, ym, lab, ha="center", va="center", fontsize=9, color=color, zorder=4,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
    margin = 2.1 if atoms is not None else 1.6
    ax.set_xlim(min(xs) - margin, max(xs) + margin)
    ax.set_ylim(min(ys) - margin + 0.4, max(ys) + margin - 0.4)
    ax.axis("off")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Line2D([], [], color="#1f5fa8", lw=1.8, label="beam reaction"),
               Line2D([], [], color="#333333", lw=1.1, label="decay (branching ratio)")]
    shown = {_hot(tree["hazard"].get(n)) for n in pos} - {None}
    for lo, name, color in HOT_CLASSES:
        if (name, color) in shown:
            handles.append(Patch(fc="white", ec=color, lw=3.0,
                                 label=f"hazard {name} (total score ≥ {lo:g}/10)"))
    if shown:
        handles.append(Line2D([], [], ls="none",
                              label="total = radiological + chemical; ☢ radioactive, ⚠ stable"))
    ax.legend(handles=handles, loc="upper left", fontsize=8.5, frameon=False)
    title = f"{_route(st, di)}: reactions and decay chains"
    if atoms is not None:
        title += ("\nbox and text size grow with the number of atoms (log scale, "
                  f"{SCALE_DECADES} decades below the most abundant product); target not scaled")
    if subtitle:
        title += "\n" + subtitle
    ax.set_title(title, fontsize=10.5)
    if own:
        fig.tight_layout()
    return fig


def _atoms_at(st, tree: dict, times, net: Network | None = None) -> list[dict]:
    """{nuclide: atoms} of every tree nuclide at each time [s] (the run's irradiation)."""
    net = net or network(st)
    inv = inventory(net, np.asarray(times, dtype=float))
    return [{n: float(inv[n][k]) for n in tree["nodes"]} for k in range(len(times))]


def _moment(st, t: float) -> str:
    """'after 6 h of irradiation' / 'end of irradiation (1 d)' / '1 d into cooling ...'."""
    t_irr = float(st.Tir)
    if abs(t - t_irr) < 1e-6 * max(t_irr, 1.0):
        return f"end of irradiation ({_duration(t_irr)})"
    if t < t_irr:
        return f"after {_duration(t)} of irradiation"
    return f"{_duration(t - t_irr)} into cooling (irradiated {_duration(t_irr)})"


def plot_decay_tree(st, di: Nuclide, path: str, net: Network | None = None,
                    at_time: float | None = None, **kw) -> dict:
    """Branching tree of ``decay_tree``: columns are steps from the target.

    With ``at_time`` [s from the start of irradiation], each box is scaled by the number
    of atoms of its nuclide at that time (log scale) and states it.
    """
    plt = _plt()
    net = net or network(st)
    tree = decay_tree(st, di, net=net, **kw)
    pos = _tree_layout(tree)
    atoms = _atoms_at(st, tree, [at_time], net)[0] if at_time is not None else None
    fig = _draw_tree(st, di, tree, pos, atoms, _moment(st, at_time) if at_time is not None else "")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    if atoms is not None:
        tree["atoms"] = atoms
    return tree


def default_frame_times(st, n: int = 5) -> list[float]:
    """Frame times [s]: 5 % into the irradiation, then evenly to its end, then evenly
    through the cooling (``n`` = 5: 5 %, 50 % and 100 % of Tirrad, mid and end of cooling)."""
    t_irr, t_cool = float(st.Tir), float(st.Tco)
    t_cool = t_cool if t_cool > 0 else t_irr
    n_irr = (n + 1) // 2
    irr = [t_irr * max(0.05, k / (n_irr - 1)) for k in range(n_irr)] if n_irr > 1 else [t_irr]
    cool = [t_irr + t_cool * k / (n - n_irr) for k in range(1, n - n_irr + 1)]
    return irr + cool


def animate_decay_tree(st, di: Nuclide, path: str, times=None, net: Network | None = None,
                       seconds_per_frame: float = 1.5, **kw) -> dict:
    """Animated GIF: the tree with boxes scaled by amount, over the DI's mass during the run.

    One frame per time (default ``default_frame_times``: five, from early irradiation to
    the end of cooling). Below the tree, the DI's mass over the run's irradiation and
    cooling, with a red line at the frame's time. The layout and image size are the same
    in every frame, so only the boxes and the time line move.
    """
    from matplotlib.gridspec import GridSpec
    from PIL import Image
    plt = _plt()
    net = net or network(st)
    tree = decay_tree(st, di, net=net, **kw)
    pos = _tree_layout(tree)
    times = list(default_frame_times(st) if times is None else times)
    all_atoms = _atoms_at(st, tree, times, net)
    # The DI's mass over the whole run, for the panel below the tree
    t_irr, t_end = float(st.Tir), float(st.Tir) + float(st.Tco)
    t_end = max(t_end, max(times))
    curve_t = np.union1d(np.linspace(0.0, t_end, 400), [t_irr])
    grams = np.asarray(inventory(net, curve_t)[di], dtype=float) * molar_mass(st, di[0], di[1]) / float(AVOGADRO)
    unit, scale = _time_unit(t_end)
    w, h = _tree_figsize(pos, True)
    h = max(3.0, 0.85 * h)                      # the tree needs less height above the mass panel
    frames = []
    for t, atoms in zip(times, all_atoms):
        fig = plt.figure(figsize=(w, h + 2.6))
        gs = GridSpec(2, 3, figure=fig, height_ratios=[h, 2.6], width_ratios=[0.2, 0.6, 0.2], hspace=0.12)
        _draw_tree(st, di, tree, pos, atoms, _moment(st, t), ax=fig.add_subplot(gs[0, :]))
        ax = fig.add_subplot(gs[1, 1])
        ax.plot(curve_t / scale, grams, color="#1f5fa8", lw=2)
        ax.axvline(t_irr / scale, color="0.4", ls=":", lw=1.2)
        ax.text(t_irr / scale, 1.0, " end of irradiation", transform=ax.get_xaxis_transform(),
                va="top", fontsize=8.5, color="0.3")
        m_now = float(np.interp(t, curve_t, grams))
        ax.axvline(t / scale, color="#c0392b", lw=2.2)
        ax.plot([t / scale], [m_now], "o", color="#c0392b", ms=7)
        right = t > 0.7 * t_end          # label on the left of the line near the right edge
        ax.annotate(f"{m_now:.3e} g", (t / scale, m_now), xytext=(-8 if right else 8, 6),
                    textcoords="offset points", ha="right" if right else "left",
                    fontsize=9, color="#c0392b")
        ax.set_xlim(0, t_end / scale)
        ax.set_ylim(0, grams.max() * 1.15 if grams.max() > 0 else 1)
        ax.set_xlabel(f"time from start of irradiation [{unit}]")
        ax.set_ylabel(f"{_name(di)} [g]")
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))
        ax.grid(alpha=0.25)
        fig.subplots_adjust(left=0.03, right=0.97, top=0.88, bottom=0.1)
        # Twice: arrows are clipped to the boxes, whose size is known only after a draw
        fig.canvas.draw()
        fig.canvas.draw()
        fw, fh = fig.canvas.get_width_height()
        frames.append(Image.frombuffer("RGBA", (fw, fh), bytes(fig.canvas.buffer_rgba()),
                                       "raw", "RGBA", 0, 1).convert("RGB"))
        plt.close(fig)
    size = frames[0].size
    frames = [f if f.size == size else f.resize(size) for f in frames]
    frames[0].save(path, save_all=True, append_images=frames[1:], loop=0,
                   duration=int(seconds_per_frame * 1000))
    tree["times"], tree["atoms"], tree["grams"] = times, all_atoms, (curve_t, grams)
    return tree


# ----------------------------------------------------------------------------
# All figures of a run
# ----------------------------------------------------------------------------

FIGURES = ("mass_vs_irradiation_time.png", "activity.png", "activities_all.png", "layers.png",
           "decay_tree.png", "decay_tree_scaled.png", "decay_tree.gif", "figures_summary.txt")


def eoi_activities(st, net: Network) -> dict:
    """Activity [Bq] at the end of irradiation of every nuclide of the network."""
    inv = inventory(net, [float(st.Tir)])
    return {n: float(inv.activity(n)[0]) for n in inv.nuclides if n != OUTSIDE}


def default_daughter(st, net: Network) -> Nuclide | None:
    """The daughter of the run: the product (not the target) with the largest activity at the
    end of irradiation. None when the run makes no radioactive product."""
    target = net.irr.target
    acts = {n: a for n, a in eoi_activities(st, net).items() if n != target and a > 0}
    return max(acts, key=acts.get) if acts else None


def plot_all_activities(st, path: str, net: Network, n_max: int = 40) -> dict:
    """Activity [Bq] of every radionuclide the run produces (not the target), over the run's
    irradiation and cooling, with their total. The ``n_max`` largest by peak activity are
    drawn; the legend names the 12 largest."""
    plt = _plt()
    target = net.irr.target
    t_end = float(st.Tir) + float(st.Tco)
    times = np.union1d(np.linspace(0.0, t_end, 600), [float(st.Tir)])
    inv = inventory(net, times)
    act = {n: inv.activity(n) for n in inv.nuclides if n not in (OUTSIDE, target)}
    act = {n: a for n, a in act.items() if a.max() > 0}
    total = sum(act.values()) if act else np.zeros(len(times))
    drawn = sorted(act, key=lambda n: -act[n].max())[:n_max]
    unit, scale = _time_unit(t_end)
    t = times / scale
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    cmap = plt.get_cmap("tab20")
    for k, n in enumerate(drawn):
        ax.plot(t, act[n], lw=1.0, color=cmap(k % 20), label=_name(n) if k < 12 else None)
    # The total is drawn faint and behind the lines, so a product that dominates it stays visible
    ax.plot(t, total, color="black", lw=3.0, alpha=0.35, zorder=0, label="total of products")
    ax.axvline(float(st.Tir) / scale, color="0.4", ls=":", lw=1.2)
    ax.text(float(st.Tir) / scale, 1.0, " end of irradiation", transform=ax.get_xaxis_transform(),
            va="top", fontsize=8.5, color="0.3")
    ax.set_yscale("log")
    peak = total.max()
    if peak > 0:
        ax.set_ylim(peak * 1e-8, peak * 3)
    ax.set_xlim(0, t[-1])
    ax.set_xlabel(f"time from start of irradiation [{unit}]")
    ax.set_ylabel("activity [Bq]")
    ax.set_title(f"{nuc(st.Ztarget).strip()}-{st.Atarget} + {PARSYM[st.k0]}: activity of all products,"
                 f" {_duration(float(st.Tir))} irradiation + {_duration(float(st.Tco))} cooling"
                 f" ({len(act)} radionuclides, {len(drawn)} drawn)", fontsize=10)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=7.5, ncol=3, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    i_eoi = int(np.searchsorted(times, float(st.Tir)))
    return {"eoi": {n: float(act[n][i_eoi]) for n in act}, "total_eoi": float(total[i_eoi]),
            "drawn": drawn}


def make_figures(st, di: Nuclide | None, outdir: str, t_max: float | None = None) -> str:
    """Write every figure of the run into ``outdir``; the summary's text is returned.

    ``di`` is the desired isotope (the input keyword 'plot'); None means the run's daughter
    (``default_daughter``). The files are those of ``FIGURES``, and ``figures_summary.txt``
    holds the numbers behind them. ``t_max`` [s] is the longest irradiation of the mass scan
    (default: 10 DI half-lives). Raises ValueError for a natural target, for a desired isotope
    the run does not make, and when a run with no daughter has nothing to plot.
    """
    os.makedirs(outdir, exist_ok=True)

    def path(name):
        return os.path.join(outdir, name)

    net = network(st)
    if di is None:
        di = default_daughter(st, net)
        if di is None:
            raise ValueError("the run makes no radioactive product, so there is nothing to plot")
        chosen = f"{_name(di)}, the daughter (largest activity at end of irradiation)"
    else:
        chosen = f"{_name(di)}, the desired isotope (input keyword plot)"
        if not float(inventory(net, [float(st.Tir)])[di][0]) > 0:  # zeros if not in network
            raise ValueError(f"{_name(di)} is not made in this run (no atoms at end of irradiation)")
    mass = plot_mass_vs_irradiation_time(st, di, path("mass_vs_irradiation_time.png"),
                                         t_max=t_max, net=net)
    act = plot_activity(st, di, path("activity.png"), net=net)
    prod = plot_all_activities(st, path("activities_all.png"), net)
    stack = plot_layers(st, path("layers.png"))
    tree = plot_decay_tree(st, di, path("decay_tree.png"), net=net)
    plot_decay_tree(st, di, path("decay_tree_scaled.png"), net=net, at_time=float(st.Tir))
    animate_decay_tree(st, di, path("decay_tree.gif"), net=net)

    d = _duration
    lines = [f"Figures for {_route(st, di)}  ({'double hitting' if st.flaghits else 'single hit'})",
             f"Plotted: {chosen}",
             "",
             f"Optimal irradiation time: {mass['verdict']}",
             f"  DI half-life {d(mass['half_life']) if mass['half_life'] is not None else 'unknown'}; "
             f"largest mass in the scan {mass['m_peak']:.4e} g; scan up to {d(mass['times'][-1])}",
             f"  at the run's Tirrad ({d(mass['t_run'])}): {mass['m_run']:.4e} g",
             "",
             f"Activity at end of irradiation: total {act['eoi_total_Bq']:.4e} Bq, "
             f"{_name(di)} {act['eoi_di_Bq']:.4e} Bq",
             "  largest other contributors: " + ", ".join(_name(n) for n in act["top"]),
             "",
             "Stack along the beam:"]
    for s in stack:
        what = "TARGET " if s["target"] else f"layer {s['number']} "
        energies = ("not reached" if not s["reached"] else
                    f"{s['E_in']:.4g} MeV in, beam stops at {s['reach']:.4g} cm" if s["E_out"] == 0
                    else f"{s['E_in']:.4g} -> {s['E_out']:.4g} MeV")
        lines.append(f"  {what}{s['name']:8s} {s['cm']:.4g} cm   {energies}")
    lines += ["", "Decay tree edges (from -> to: kind, value):"]
    for a, b, kind, value, text in sorted(tree["edges"], key=lambda e: (tree["depth"][e[0]], e[0], e[1])):
        val = f"{value:.3e} /s" if kind == "beam" else f"{value * 100:.4g} %"
        lines.append(f"  {_name(a):9s} -> {_name(b):9s} {kind:5s} {text:10s} {val}")
    hot = sorted(((n, s) for n, s in tree["hazard"].items() if _hot(s)), key=lambda x: -x[1])
    lines += ["", "Total hazard High or above on the tree (radiological + chemical, 0-10):"]
    lines += [f"  {_name(n):9s} {s:.2f}  {_hot(s)[0]:10s} "
              + ("radioactive" if tree["radioactive"].get(n) else "stable (chemical)")
              for n, s in hot] or ["  none"]
    top = sorted(prod["eoi"].items(), key=lambda kv: -kv[1])[:15]
    lines += ["", f"Products at end of irradiation: {len(prod['eoi'])} radionuclides, total "
              f"{prod['total_eoi']:.4e} Bq; largest (activities_all.png draws {len(prod['drawn'])}):"]
    lines += [f"  {_name(n):9s} {a:.4e} Bq" for n, a in top]
    summary = "\n".join(lines) + "\n"
    with open(path("figures_summary.txt"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(summary)
    return summary
