"""Проверка версии: рост CTR в хвосте (позиции 294–299) – это эффект КОНЦА ленты, а не номера позиции.

Если версия верна, то:
  1) CTR растёт к концу каждой ленты, какой бы длины она ни была (по расстоянию до конца d = last_pos - pos);
  2) у последнего товара ленты CTR высокий при любой длине ленты, а не только у лент длиной 300.
Если неверна – подъём будет только у абсолютных позиций около 299.

Последняя позиция ленты – max(pos) по ленте (оконная функция). Группы – как в 01_ctr_by_position.py.
Выход: out/ctr_by_dist_to_end.csv, out/ctr_last_by_length.csv
"""
import time
from pathlib import Path

import duckdb

from config import POST, TRAIN
OUT = Path(__file__).parent / "out"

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
SELECT grp, feed_id, unnest(pos) AS pos, unnest(target) AS target
FROM feeds WHERE grp IS NOT NULL
""")
con.execute("""
CREATE TABLE c2 AS
SELECT *, max(pos) OVER (PARTITION BY feed_id) AS last_pos,
          max(pos) OVER (PARTITION BY feed_id) - pos AS d
FROM cand
""")
print(f"подготовка {time.time() - t0:.0f} с")

# 1) CTR по расстоянию до конца ленты
dist = con.sql("""
SELECT grp, d, count(*) AS shows, avg(target) AS ctr,
       1.96 * sqrt(avg(target) * (1 - avg(target)) / count(*)) AS ci95
FROM c2 WHERE d <= 30 GROUP BY grp, d ORDER BY grp, d
""")
dist.write_csv(str(OUT / "ctr_by_dist_to_end.csv"))

# 2) CTR последнего товара против остальных, по длине ленты
by_len = con.sql("""
SELECT grp,
       CASE WHEN last_pos = 299 THEN '299 (ровно 300)'
            ELSE lpad(CAST(last_pos // 50 * 50 AS VARCHAR), 3, '0') || '–' ||
                 CAST(last_pos // 50 * 50 + 49 AS VARCHAR) END AS len_bucket,
       count(DISTINCT feed_id) AS feeds,
       avg(target) FILTER (WHERE d = 0)  AS ctr_last,
       avg(target) FILTER (WHERE d BETWEEN 1 AND 5) AS ctr_last2to6,
       avg(target) FILTER (WHERE d > 5)  AS ctr_rest
FROM c2 GROUP BY grp, len_bucket ORDER BY grp, len_bucket
""")
by_len.write_csv(str(OUT / "ctr_last_by_length.csv"))

print(con.sql(f"""
SELECT grp, d, shows, round(ctr*100,2) AS ctr_pct, round(ci95*100,2) AS ci_pct
FROM '{OUT / 'ctr_by_dist_to_end.csv'}' WHERE d IN (0,1,2,3,5,10,20,30) ORDER BY grp, d"""))
print(con.sql(f"""
SELECT grp, len_bucket, feeds, round(ctr_last*100,2) AS last_pct,
       round(ctr_last2to6*100,2) AS d1_5_pct, round(ctr_rest*100,2) AS rest_pct
FROM '{OUT / 'ctr_last_by_length.csv'}' ORDER BY grp, len_bucket"""))
print(f"готово за {time.time() - t0:.0f} с")
