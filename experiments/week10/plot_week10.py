"""Tydzień 10: wykres do README. Liczby z train_so101.py (sukces po 50/150/300 tys. kroków)
i diagnose_so101.py (grupy według kierunku celu); ta sama ocena: 200 celów, seedy 1000–1199."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path("docs/img/week10_so101.png")
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#1f1f1e", "#6b6a64", "#e6e5e0"
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"  # te same kolory co w tygodniu 9

STEPS = [50, 150, 300]                 # tysiące kroków treningu
SAC = [39.5, 72.5, 94.0]               # sukces SAC (%)
REGULATOR = 98.5                       # ręczny regulator (%)

GROUPS = ["przodem\n(obrót < 70°, n=150)", "z boku\n(70–110°, n=46)", "za plecami\n(> 110°, n=4)"]
BY_GROUP = {                           # model: (etykieta, kolor, sukces w grupach)
    "sac150": ("SAC 150 tys.", GREEN, [79.3, 56.5, 0.0]),
    "sac300": ("SAC 300 tys.", ORANGE, [100.0, 82.6, 0.0]),
    "reg": ("ręczny regulator", BLUE, [100.0, 100.0, 25.0]),
}


def style(ax, title):
    ax.set_facecolor(SURFACE)
    ax.set_ylim(0, 105)
    ax.set_title(title, color=INK, loc="left", fontsize=11)
    ax.yaxis.grid(True, color=GRID, linewidth=1, zorder=0)
    ax.tick_params(colors=MUTED, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), facecolor=SURFACE,
                                  gridspec_kw={"width_ratios": [1, 1.35]})

# lewy: postęp SAC na tle regulatora
style(left, "Sukces SAC a długość treningu")
left.axhline(REGULATOR, color=BLUE, linewidth=2, linestyle=(0, (4, 3)), zorder=2)
left.text(STEPS[0], REGULATOR - 6, f"ręczny regulator {REGULATOR:.1f}%".replace(".", ","),
          color=INK, fontsize=9)
left.plot(STEPS, SAC, color=ORANGE, linewidth=2, marker="o", markersize=8,
          markeredgecolor=SURFACE, markeredgewidth=2, zorder=3)
for x, y in zip(STEPS, SAC):
    left.annotate(f"{y:.1f}%".replace(".", ","), (x, y), textcoords="offset points",
                  xytext=(0, -16), ha="center", color=INK, fontsize=9)
left.text(STEPS[-1] + 12, SAC[-1], "SAC", color=INK, fontsize=9, va="center")
left.set_xticks(STEPS, [f"{s} tys." for s in STEPS], color=INK)
left.set_xlim(20, 350)
left.set_xlabel("kroki treningu", color=MUTED)
left.set_ylabel("sukces na końcu epizodu (%)", color=INK)

# prawy: sukces według kierunku celu
style(right, "Sukces według kierunku celu")
x = np.arange(len(GROUPS))
width = 0.8 / len(BY_GROUP)
for i, (label, color, values) in enumerate(BY_GROUP.values()):
    xs = x + (i - (len(BY_GROUP) - 1) / 2) * width
    right.bar(xs, values, width, label=label, color=color, edgecolor=SURFACE, linewidth=2, zorder=3)
    for xi, v in zip(xs, values):
        if v == 0:                     # słupek zerowy jest niewidoczny, więc podpisujemy go
            right.text(xi, 1.5, "0%", ha="center", color=MUTED, fontsize=8)
right.set_xticks(x, GROUPS, color=INK)
right.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=len(BY_GROUP),
             frameon=False, labelcolor=INK)

fig.suptitle("SO101Reach (MuJoCo): 200 celów, ten sam sprawdzian dla każdego modelu",
             color=INK, x=0.01, ha="left", fontsize=12)
fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=150, facecolor=SURFACE)
print(f"zapisano {OUT}")