"""Доля целевых действий (далее CTR) по позиции показа: случайные ленты против ранжированных.

Случайная лента – кандидаты перемешаны до показа, поэтому зависимость CTR от позиции в ней
показывает только эффект самой позиции (внимание пользователя). В ранжированной ленте к нему
добавляется то, что система ставит наверх более подходящие товары.

Группы берутся из апостериорной вероятности «лента случайная» (work/rand/posterior.parquet):
  random – post > 0.9,  ranked – post < 0.01.
Оговорка данных: из лент удалены уже просмотренные пользователем товары, поэтому
в pos бывают пропуски; позиция – исходная, с 0.

Выход: out/ctr_by_position.csv, out/ctr_by_position_bucket.csv
"""
import time
from pathlib import Path

import duckdb

from config import POST, TRAIN
OUT = Path(__file__).parent / "out"
OUT.mkdir(exist_ok=True)

con = duckdb.connect()
con.execute("SET threads=4; SET memory_limit='6GB'")

t0 = time.time()
con.execute(f"""
CREATE TABLE cand AS
WITH feeds AS (
    SELECT f.feed_id, f.pos, f.target,
           CASE WHEN p.post > 0.9 THEN 'random'
                WHEN p.post < 0.01 THEN 'ranked' END AS grp
    FROM read_parquet('{TRAIN}') f
    JOIN read_parquet('{POST}') p USING (feed_id)
)
SELECT grp, unnest(pos) AS pos, unnest(target) AS target
FROM feeds
WHERE grp IS NOT NULL
""")
print("кандидатов:", con.sql("SELECT grp, count(*) FROM cand GROUP BY grp ORDER BY grp").fetchall(),
      f"{time.time() - t0:.0f} с")

# по каждой позиции: показы, действия, CTR, 95% интервал (нормальное приближение)
# и CTR относительно позиции 0 той же группы – оконная функция
by_pos = con.sql("""
WITH agg AS (
    SELECT grp, pos, count(*) AS shows, sum(target) AS actions, avg(target) AS ctr
    FROM cand GROUP BY grp, pos
)
SELECT grp, pos, shows, actions, ctr,
       1.96 * sqrt(ctr * (1 - ctr) / shows) AS ci95,
       ctr / first_value(ctr) OVER (PARTITION BY grp ORDER BY pos) AS ctr_rel_top
FROM agg
ORDER BY grp, pos
""")
by_pos.write_csv(str(OUT / "ctr_by_position.csv"))

# корзины по 10 позиций – меньше шума
by_bucket = con.sql("""
SELECT grp, pos // 10 * 10 AS pos_from, count(*) AS shows, sum(target) AS actions,
       avg(target) AS ctr, 1.96 * sqrt(avg(target) * (1 - avg(target)) / count(*)) AS ci95
FROM cand GROUP BY grp, pos_from ORDER BY grp, pos_from
""")
by_bucket.write_csv(str(OUT / "ctr_by_position_bucket.csv"))

print(con.sql("""
SELECT grp, pos, shows, round(ctr*100, 3) AS ctr_pct, round(ci95*100, 3) AS ci_pct, round(ctr_rel_top, 3) AS rel
FROM read_csv(?) WHERE pos IN (0,1,2,3,4,5,9,19,29,49,99,149,199,249,299) ORDER BY grp, pos
""", params=[str(OUT / "ctr_by_position.csv")]))
print(f"готово за {time.time() - t0:.0f} с")
