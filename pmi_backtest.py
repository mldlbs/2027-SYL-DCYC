"""检验制造业 PMI 从业人员指数能否改善城镇调查失业率预测（扩展窗口样本外回测）

对照: x[t+h] = a + b*x[t]                      (x = 去季节后的失业率)
加PMI: x[t+h] = a + b*x[t] + c*(PMI - 50)
两者唯一区别是 PMI 项。主设定用当月 PMI; 三个月均值、"当月已知下月PMI"是事先列出的备选。
用法: python pmi_backtest.py
"""
import csv
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
rng = np.random.default_rng(2027)

def load(name, col, first):
    with open(HERE / name, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    y0, m0 = map(int, first.split("-"))
    for i, r in enumerate(rows):
        n = m0 - 1 + i
        assert r["month"] == f"{y0 + n//12}-{n%12+1:02d}", f"{name}: 月份不连续 {r['month']}"
    assert rows[-1]["month"] == "2026-11", f"{name}: 本版本要求数据截止 2026-11"
    return np.array([float(r[col]) for r in rows])

u = load("urban_unemployment.csv", "rate", "2018-01")
p_all = load("pmi_employment.csv", "value", "2017-01")
pmi = p_all[12:] - 50                                   # 与 u 对齐, 2018-01 起
pmi3 = np.convolve(p_all, np.ones(3)/3, "valid")[10:] - 50
assert len(pmi) == len(u) == len(pmi3)
idx = lambda y, m: (y-2018)*12 + m-1
FEB2020 = idx(2020, 2)

def season(y):
    n = len(y)//12
    Y = y[:n*12].reshape(n, 12)
    s = (Y - Y.mean(1, keepdims=True)).mean(0)
    return s - s.mean()

def forecast(origin, h, spec, drop=()):
    """只用 origin 及以前的失业率, 预测 origin+h。drop: 训练时剔除的月份下标"""
    tr = u[:origin+1]; s = season(tr); x = tr - s[np.arange(len(tr)) % 12]
    t = np.array([i for i in range(2, origin-h+1) if i not in drop and i+h not in drop])
    def cols(i):
        c = [np.ones(len(i)), x[i]]
        if spec == "pmi":   c.append(pmi[i])
        if spec == "pmi3":  c.append(pmi3[i])
        if spec == "next":  c.append(pmi[i+1])            # 预测月前一步: PMI 比失业率早约半个月发布
        return np.column_stack(c)
    b = np.linalg.lstsq(cols(t), x[t+h], rcond=None)[0]
    return float((cols(np.array([origin])) @ b)[0] + s[(origin+h) % 12])

def block_ci(d, block, B=5000):
    """损失差的移动区块自助法 90% 区间（重叠预测误差自相关）"""
    n = len(d); k = int(np.ceil(n/block))
    starts = rng.integers(0, n-block+1, size=(B, k))
    m = (starts[..., None] + np.arange(block)).reshape(B, -1)[:, :n]
    return np.percentile(d[m].mean(1), [5, 95])

def run(first_origin, drop, label):
    print(f"\n== {label} ==")
    print("步长  次数  无PMI   当月PMI  三月均值  下月PMI(仅1步)  当月PMI-无PMI 的90%区间")
    for h in (1, 2, 3, 6, 12):
        os_ = range(first_origin, len(u)-h)
        specs = ["base", "pmi", "pmi3"] + (["next"] if h == 1 else [])
        e = {k: np.array([abs(forecast(o, h, k, drop) - u[o+h]) for o in os_]) for k in specs}
        lo, hi = block_ci(e["pmi"] - e["base"], max(h, 6))
        nxt = f"{e['next'].mean():.3f}" if "next" in e else "  -  "
        print(f"{h:>3}  {len(os_):>4}  {e['base'].mean():.3f}   {e['pmi'].mean():.3f}    {e['pmi3'].mean():.3f}     {nxt}           {lo:+.3f} ~ {hi:+.3f}")

def annual(drop, label):
    print(f"\n-- 年度均值回测（起点为上年11月）{label} --")
    print("年   实际   无PMI  当月PMI  三月均值")
    err = {k: [] for k in ("base", "pmi", "pmi3")}
    for Y in range(2021, 2027):
        o = idx(Y-1, 11); months = 11 if Y == 2026 else 12
        act = u[idx(Y, 1):idx(Y, 1)+months].mean()
        med = {k: np.mean([forecast(o, h, k, drop) for h in range(2, months+2)]) for k in err}
        for k in err: err[k].append(abs(med[k]-act))
        print(f"{Y} {act:.2f}   {med['base']:.2f}   {med['pmi']:.2f}     {med['pmi3']:.2f}")
    print("平均绝对误差", {k: round(float(np.mean(v)), 3) for k, v in err.items()})
    print("去掉 2021 年后  ", {k: round(float(np.mean(v[1:])), 3) for k, v in err.items()})

first = idx(2020, 12)                                   # 至少 3 年训练数据
run(first, (), "全部数据, 起点 2020-12 起")
run(first, (FEB2020,), "训练时剔除 2020-02 极端值")
run(idx(2022, 12), (), "只评估 2023 年以后的起点")
annual((), "全部数据")
annual((FEB2020,), "剔除 2020-02")

o = len(u)-1
print("\n-- 2027 均值测算（起点 2026-11）--")
for drop, label in (((), "全部数据"), ((FEB2020,), "剔除2020-02")):
    print(label, {k: round(float(np.mean([forecast(o, h, k, drop) for h in range(2, 14)])), 2) for k in ("base", "pmi", "pmi3")})
