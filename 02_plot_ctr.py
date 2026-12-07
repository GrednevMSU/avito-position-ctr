"""График CTR по позиции: случайные и ранжированные ленты (из out/ctr_by_position.csv)."""
from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).parent / "out"
d = duckdb.sql(f"SELECT * FROM '{OUT / 'ctr_by_position.csv'}' ORDER BY grp, pos").pl()

fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
style = {"random": ("#d62728", "случайный порядок (≈88 тыс. лент)"),
         "ranked": ("#1f77b4", "ранжированные (≈2,2 млн лент)")}
for grp, (color, label) in style.items():
    g = d.filter(d["grp"] == grp)
    x, y, ci = g["pos"].to_numpy(), g["ctr"].to_numpy() * 100, g["ci95"].to_numpy() * 100
    for ax in axes:
        ax.plot(x, y, color=color, lw=1.4, label=label)
        ax.fill_between(x, y - ci, y + ci, color=color, alpha=0.2, lw=0)

axes[0].set_xlim(0, 299)
axes[0].set_title("Все позиции 0–299")
axes[1].set_xlim(0, 30)
axes[1].set_ylim(0, 14)
axes[1].set_title("Начало ленты, позиции 0–30")
for ax in axes:
    ax.set_xlabel("позиция в ленте (с 0)")
    ax.set_ylabel("доля целевых действий, %")
    ax.grid(alpha=0.3)
axes[0].legend(loc="upper center")
fig.suptitle("Avito ML Cup 2026, train: CTR по позиции; полоса – 95% интервал", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "ctr_by_position.png", dpi=150)
print(OUT / "ctr_by_position.png")
