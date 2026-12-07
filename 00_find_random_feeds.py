"""Детектор рандомизированных лент train.

1) классификатор «лента похожа на val» по агрегатам кандидатов (f1..f5, категории, длины) — обучение: 8 train-файлов
   (не из набора feats) против всего val;
2) разметка всех train-файлов: p_val + корреляции позиции показа с f (в рандомной выдаче ≈ 0).
Выход: work/rand/pval_XXXX.parquet (feed_id, p_val, c_pf1, c_pf3, c_pf5, n, nt, part).
"""
import glob, os, sys
import numpy as np, polars as pl, lightgbm as lgb

from config import DATA, RAND_DIR

C = str(DATA)
OUT = str(RAND_DIR)
os.makedirs(OUT, exist_ok=True)


def feed_aggs(files, with_pos):
    cols = ["feed_id", "f1", "f2", "f3", "f4", "f5", "category_id", "history__item_id", "target"] + (["pos"] if with_pos else [])
    d = pl.read_parquet(files, columns=cols)
    d = d.with_columns(pl.col("f1").list.len().alias("n"), pl.col("history__item_id").list.len().alias("hl"),
                       pl.col("target").list.sum().alias("nt")).drop("history__item_id")
    lc = ["f1", "f2", "f3", "f4", "f5", "category_id"] + (["pos"] if with_pos else [])
    e = d.select("feed_id", *lc).explode(lc)
    ag = [pl.col(f"f{k}").quantile(q).alias(f"f{k}_q{int(q*100)}") for k in range(1, 6) for q in (0.1, 0.25, 0.5, 0.75, 0.9)]
    ag += [pl.col(f"f{k}").mean().alias(f"f{k}_m") for k in range(1, 6)] + [pl.col(f"f{k}").std().alias(f"f{k}_s") for k in range(1, 6)]
    ag += [pl.col("category_id").n_unique().alias("ncat"),
           (pl.col("category_id").mode().first() == pl.col("category_id")).mean().alias("cat_top_share")]
    if with_pos:
        ag += [pl.corr("pos", f"f{k}", method="spearman").fill_nan(None).alias(f"c_pf{k}") for k in (1, 3, 5)]
    a = e.group_by("feed_id").agg(ag)
    return d.select("feed_id", "n", "hl", "nt").join(a, on="feed_id", how="left", maintain_order="left")


files = sorted(glob.glob(f"{C}/train/impressions/*.parquet"))
feat_set = set(files[::32][:16]) | set(files[::8][:64])
neg = [f for f in files[5::61] if f not in feat_set][:8]
print("neg files", [os.path.basename(f) for f in neg], flush=True)
tr = feed_aggs(neg, True)
va = feed_aggs(sorted(glob.glob(f"{C}/val/impressions/*.parquet")), False)
X = [c for c in va.columns if c not in ("feed_id", "nt")]
Xa = np.vstack([tr.select(X).to_numpy(), va.select(X).to_numpy()]).astype(np.float32)
y = np.r_[np.zeros(tr.height), np.ones(va.height)]
params = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=50, verbose=-1, feature_fraction=0.8,
              num_threads=4)
rng = np.random.default_rng(0)
fold = rng.integers(0, 5, len(y))
oof = np.zeros(len(y))
for k in range(5):
    m = lgb.train(params, lgb.Dataset(Xa[fold != k], y[fold != k]), 400)
    oof[fold == k] = m.predict(Xa[fold == k])
from sklearn.metrics import roc_auc_score
print(f"train feeds {tr.height} val feeds {va.height} AUC {roc_auc_score(y, oof):.4f}", flush=True)
m = lgb.train(params, lgb.Dataset(Xa, y), 400)
m.save_model(f"{OUT}/clf.txt")
pl.DataFrame({"feed_id": va["feed_id"], "p_val": oof[y == 1]}).write_parquet(f"{OUT}/val_oof.parquet")

todo = files if len(sys.argv) < 2 else files[:int(sys.argv[1])]
for i, f in enumerate(todo):
    part = os.path.basename(f).split("-")[1]
    out = f"{OUT}/pval_{part}.parquet"
    if os.path.exists(out):
        continue
    t = feed_aggs([f], True)
    t = t.with_columns(pl.Series("p_val", m.predict(t.select(X).to_numpy().astype(np.float32))), pl.lit(part).alias("part"))
    t.select("feed_id", "part", "p_val", "c_pf1", "c_pf3", "c_pf5", "n", "nt", "hl").write_parquet(out)
    if i % 32 == 0:
        print(i, part, flush=True)
print("DONE", flush=True)
