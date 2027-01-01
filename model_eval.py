"""候选模型比较：扩展窗口滚动回测。候选和分期在运行本脚本前定下；此前看过原模型的回测结果，留出期并非完全干净。
总体率: M0 现模型 / M1 历史均值 / M2 两者平均 / M3 稳健AR / M4 向近36月均值回归
选型期: 目标在 2023-12 及以前; 留出期: 起点在 2023-12 及以后
"""
import csv
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
def load(name, first):
    rows = list(csv.DictReader(open(HERE/name, encoding="utf-8")))
    y0, m0 = map(int, first.split("-"))
    for i, r in enumerate(rows):
        n = m0-1+i
        assert r["month"] == f"{y0+n//12}-{n%12+1:02d}", (name, r["month"])
    assert rows[-1]["month"] == "2026-11"
    return np.array([float(r["rate"]) for r in rows])
u = load("urban_unemployment.csv", "2018-01")
y = load("youth_unemployment.csv", "2023-12")

def season(tr, median=False):
    n = len(tr)//12; Y = tr[:n*12].reshape(n, 12); D = Y - Y.mean(1, keepdims=True)
    s = np.median(D, 0) if median else D.mean(0)
    return s - s.mean()
def ar1(x, robust=False):
    X = np.column_stack([np.ones(len(x)-1), x[:-1]]); t = x[1:]; w = np.ones(len(t))
    for _ in range(30 if robust else 1):
        b = np.linalg.lstsq(X*np.sqrt(w)[:, None], t*np.sqrt(w), rcond=None)[0]
        if robust:
            e = t - X@b; sc = 1.4826*np.median(np.abs(e-np.median(e))) + 1e-9
            w = np.minimum(1, 1.345*sc/(np.abs(e)+1e-12))
    return b

def headline(o, H):
    """返回 {模型: 未来 1..H 月点预测}"""
    tr = u[:o+1]; mo = np.arange(len(tr)) % 12; fm = (np.arange(1, H+1)+o) % 12
    s = season(tr); x = tr - s[mo]; b = ar1(x)
    def path(b, last):
        out = []
        for _ in range(H): last = b[0] + b[1]*last; out.append(last)
        return np.array(out)
    m0 = path(b, x[-1]) + s[fm]
    m1 = x.mean() + s[fm]
    s3 = season(tr, median=True); x3 = tr - s3[mo]
    m3 = path(ar1(x3, robust=True), x3[-1]) + s3[fm]
    mu = x[-36:].mean(); phi = float(np.clip(b[1], 0, 0.98))
    m4 = mu + phi**np.arange(1, H+1)*(x[-1]-mu) + s[fm]
    return {"M0": m0, "M1": m1, "M2": (m0+m1)/2, "M3": m3, "M4": m4}

END23 = (2023-2018)*12 + 11
first = 35                                            # 起点从 2020-12
names = ["M0", "M1", "M2", "M3", "M4"]
fc = {o: headline(o, 13) for o in range(first, len(u)-1)}
def show(title, pairs):
    print(f"{title:28s} n={len(pairs[0]):3d} " + "  ".join(f"{k} {np.mean(p):.3f}" for k, p in zip(names, pairs)))
def horiz(cond, hs):
    return [[abs(fc[o][k][h-1]-u[o+h]) for o in fc for h in hs if o+h < len(u) and cond(o, h)] for k in names]
def annual(cond):
    return [[abs(fc[o][k][1:13].mean() - u[o+2:o+14].mean()) for o in fc if o+13 < len(u) and cond(o)] for k in names]
print("== 总体率 平均绝对误差 ==")
for lab, hs in (("步长1-3", range(1, 4)), ("步长4-6", range(4, 7)), ("步长7-13", range(7, 14))):
    show(lab+" 选型期", horiz(lambda o, h: o+h <= END23, hs))
    show(lab+" 留出期", horiz(lambda o, h: o >= END23, hs))
show("未来12月均值 选型期", annual(lambda o: o+13 <= END23))
show("未来12月均值 留出期", annual(lambda o: o >= END23))
show("未来12月均值 全部", annual(lambda o: True))
print("2027均值点预测", {k: round(float(headline(len(u)-1, 13)[k][1:].mean()), 2) for k in names})

# ---------- 青年率 ----------
d = y[12:] - y[:-12]                                   # 2024-12 起
def youth(o, H):
    """o: y 中起点下标(含)"""
    tr = y[:o+1]; dd = tr[12:]-tr[:-12]; mu = dd.mean(); z = dd-mu
    phi = float(np.clip(z[1:]@z[:-1]/(z[:-1]@z[:-1]+1e-12), 0, 0.9))
    phi0 = float(np.clip(dd[1:]@dd[:-1]/(dd[:-1]@dd[:-1]+1e-12), 0, 0.95))
    k = np.arange(1, H+1)
    diffs = {"Y0现模型": 0.5*mu + phi**k*(dd[-1]-0.5*mu), "Y1同上年": 0*k, "Y2全漂移": mu + phi**k*(dd[-1]-mu),
             "Y3末差衰减": phi0**k*dd[-1], "Y4末差保持": 0*k + dd[-1]}
    base = np.array([y[o+h-12] for h in k])
    return {n: base + v for n, v in diffs.items()}
print("\n== 青年率 平均绝对误差 (起点 2025-05 起) ==")
start = 17                                             # 2025-05
yfc = {o: youth(o, 12) for o in range(start, len(y)-1)}
ynames = list(yfc[start])
for lab, hs in (("步长1-3", range(1, 4)), ("步长4-6", range(4, 7)), ("步长7-12", range(7, 13)), ("全部", range(1, 13))):
    err = {n: [abs(yfc[o][n][h-1]-y[o+h]) for o in yfc for h in hs if o+h < len(y)] for n in ynames}
    print(f"{lab:8s} n={len(err[ynames[0]]):3d} " + "  ".join(f"{n} {np.mean(v):.3f}" for n, v in err.items()))
