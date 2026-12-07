"""CTR по позиции без концов лент – поправка на то, как собрана выборка train.

Из 03_feed_end.py: в train только ленты с ≥1 действием, и лента обрывается на действии
(на последнем товаре или через две позиции после него). Поэтому три последних товара каждой
ленты (r = 0, 1, 2 по номеру с конца) из расчёта убираются.

Выход: out/ctr_clean_vs_naive.csv, out/ctr_clean_vs_naive.png
"""
import time
from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import POST, TRAIN
OUT = Path(__file__).parent / "out"
DROP_LAST = 3

con = duckdb.connect()
con.execute("SET threads=4; SET memory_limit='6GB'")
t0 = time.time()
con.execute(f"""
CREATE TABLE c AS
WITH feeds AS (
    SELECT f.feed_id, f.pos, f.target,
           CASE WHEN p.post > 0.9 THEN 'random'
                WHEN p.post < 0.01 THEN 'ranked' END AS grp
    FROM read_parquet('{TRAIN}') f
    JOIN read_parquet('{POST}') p USING (feed_id)
)
SELECT grp, feed_id, unnest(pos) AS pos, unnest(target) AS target
FROM feeds WHERE grp IS NOT NULL
""")
res = con.sql(f"""
WITH r AS (
    SELECT *, row_number() OVER (PARTITION BY feed_id ORDER BY pos DESC) - 1 AS r FROM c
),
naive AS (
    SELECT grp, pos, 'naive' AS kind, count(*) AS shows, avg(target) AS ctr FROM r GROUP BY grp, pos
),
clean AS (
    SELECT grp, pos, 'clean' AS kind, count(*) AS shows, avg(target) AS ctr
    FROM r WHERE r >= {DROP_LAST} GROUP BY grp, pos
)
SELECT *, 1.96 * sqrt(ctr * (1 - ctr) / shows) AS ci95,
       ctr / first_value(ctr) OVER (PARTITION BY grp, kind ORDER BY pos) AS ctr_rel_top
FROM (SELECT * FROM naive UNION ALL SELECT * FROM clean)
ORDER BY grp, kind, pos
""")
res.write_csv(str(OUT / "ctr_clean_vs_naive.csv"))
d = res.pl()
print(f"посчитано за {time.time() - t0:.0f} с")

print(con.sql(f"""
SELECT grp, kind, pos, shows, round(ctr*100, 2) AS ctr_pct, round(ctr_rel_top, 3) AS rel
FROM '{OUT / 'ctr_clean_vs_naive.csv'}'
WHERE pos IN (0, 1, 2, 3, 4, 9, 19, 49, 99, 199, 280, 290, 295)
ORDER BY grp, kind DESC, pos"""))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
colors = {"random": "#d62728", "ranked": "#1f77b4"}
names = {"random": "случайный порядок", "ranked": "ранжированные"}
for grp in ("random", "ranked"):
    for kind, ls, lab in (("naive", ":", "все товары"), ("clean", "-", "без 3 последних товаров ленты")):
        g = d.filter((d["grp"] == grp) & (d["kind"] == kind))
        x, y, ci = g["pos"].to_numpy(), g["ctr"].to_numpy() * 100, g["ci95"].to_numpy() * 100
        axes[0].plot(x, y, color=colors[grp], ls=ls, lw=1.3, label=f"{names[grp]}, {lab}")
        if kind == "clean":
            axes[0].fill_between(x, y - ci, y + ci, color=colors[grp], alpha=0.2, lw=0)
            axes[1].plot(x, g["ctr_rel_top"].to_numpy(), color=colors[grp], lw=1.3, label=names[grp])
axes[0].set_xlim(0, 299)
axes[0].set_title("CTR по позиции: наивно и с поправкой")
axes[0].set_ylabel("доля целевых действий, %")
axes[0].legend(fontsize=8, loc="upper center")
axes[1].set_xlim(0, 100)
axes[1].set_ylim(0, 1.15)
axes[1].axhline(1, color="gray", lw=0.8)
axes[1].set_title("С поправкой, относительно позиции 0")
axes[1].set_ylabel("CTR / CTR на позиции 0")
axes[1].legend(fontsize=9)
for ax in axes:
    ax.set_xlabel("позиция в ленте (с 0)")
    ax.grid(alpha=0.3)
fig.suptitle("Avito ML Cup 2026, train: поправка на обрезку лент по действию", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "ctr_clean_vs_naive.png", dpi=150)
print(OUT / "ctr_clean_vs_naive.png")
