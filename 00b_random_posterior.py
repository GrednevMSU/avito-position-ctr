"""Апостериорная вероятность «лента рандомизирована» = априор по бину p_val (из средней корреляции pos~f в бине)
× правдоподобие наблюдаемых корреляций pos~f1/f3/f5 (рандом: N(0, R/(n-1)); прод: эмпирическая гауссиана по n-бинам).
Выход: work/rand/posterior.parquet (feed_id, part, p_val, prior, post)."""
import numpy as np, polars as pl

from config import POST, RAND_DIR

t = pl.read_parquet(str(RAND_DIR / "pval_*.parquet")).drop_nulls(["c_pf1", "c_pf3", "c_pf5"])
t = t.with_columns(pl.col("p_val").rank(descending=True).truediv(pl.len()).alias("pr"))
C = ["c_pf1", "c_pf3", "c_pf5"]
ranked = t.filter(pl.col("pr") > 0.5)
ref = ranked.select(C).mean().row(0)
# априор по мелким бинам ранга p_val: доля рандома = 1 - mean(c)/ref (усреднение по трём f)
edges = np.r_[0, np.geomspace(0.002, 0.5, 30), 1.0]
t = t.with_columns(pl.col("pr").cut(list(edges[1:-1]), labels=[str(i) for i in range(len(edges) - 1)]).alias("b"))
pb = t.group_by("b").agg([pl.col(c).mean() for c in C]).with_columns(
    (1 - sum(pl.col(c) / r for c, r in zip(C, ref)) / 3).clip(0.001, 0.999).alias("prior")).select("b", "prior")
t = t.join(pb, on="b", how="left")
X = t.select(C).to_numpy()
n = t["n"].to_numpy().astype(float)
# рандом: корреляционная матрица между c_pf* из почти чистых рандомных лент (top 0.5%), масштаб 1/(n-1)
top = t.filter(pl.col("pr") < 0.005)
Xt = top.select(C).to_numpy() * np.sqrt(top["n"].to_numpy()[:, None] - 1)
Sr = np.cov(Xt.T)
print("random: mean", Xt.mean(0) / np.sqrt(top["n"].mean() - 1), "scaled cov diag", np.diag(Sr))
# прод: среднее и ковариация по n-бинам
nb = np.digitize(n, [30, 50, 80, 120, 180, 250])
logr = np.zeros(len(t))
for b in np.unique(nb):
    m = nb == b
    rk = (ranked.with_columns(pl.Series("nb", np.digitize(ranked["n"].to_numpy(), [30, 50, 80, 120, 180, 250]))).filter(pl.col("nb") == b))
    Xk = rk.select(C).to_numpy()
    mu_k, Sk = Xk.mean(0), np.cov(Xk.T)
    Xm = X[m]
    Sri = Sr[None] / (n[m] - 1)[:, None, None]
    def ll(Xm, mu, S):
        d = Xm - mu
        Si = np.linalg.inv(S)
        if Si.ndim == 2:
            q = np.einsum("ij,jk,ik->i", d, Si, d); ld = np.linalg.slogdet(S)[1]
        else:
            q = np.einsum("ij,ijk,ik->i", d, Si, d); ld = np.linalg.slogdet(S)[1]
        return -0.5 * (q + ld)
    logr[m] = ll(Xm, 0, Sri) - ll(Xm, mu_k, Sk)
    print(f"n-bin {b}: feeds {m.sum()}, ranked mu {np.round(mu_k, 3)}, sd {np.round(np.sqrt(np.diag(Sk)), 3)}")
pr = t["prior"].to_numpy()
post = 1 / (1 + (1 - pr) / pr * np.exp(-np.clip(logr, -30, 30)))
t = t.with_columns(pl.Series("post", post))
print("sum prior", pr.sum(), "sum post", post.sum())
for th in (0.5, 0.7, 0.9):
    s = t.filter(pl.col("post") > th)
    print(f"post>{th}: {s.height} feeds, mean c_pf1 {s['c_pf1'].mean():.4f}  (est purity {1 - s['c_pf1'].mean() / ref[0]:.3f})")
t.select("feed_id", "part", "p_val", "pr", "prior", "post").write_parquet(POST)
