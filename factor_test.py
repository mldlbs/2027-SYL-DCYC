"""遗漏因素回测。规则在运行前定下：
  直接回归 x[t+h] = a + b*x[t] (+ c*z)，x 为扣除中位数季节项的总体失业率，Huber 权重拟合；有无因素用同一训练样本。
  主指标: 起点后第 2-13 个月均值的绝对误差。选型期: 目标 <= 2023-12；留出期: 起点 >= 2023-12。
  采用条件: 两期误差都下降，且全部起点的误差差值 90% 区间(12个月移动区块自助法)整体低于 0。
"""
import csv, datetime as dt
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
def read(name, col="value"):
    return {r["month"]: float(r[col]) for r in csv.DictReader(open(HERE/name, encoding="utf-8"))}
MONTHS = [f"{2018+i//12}-{i%12+1:02d}" for i in range(12*10)]
urb = read("urban_unemployment.csv", "rate"); N = len(urb)
assert list(urb) == MONTHS[:N] and MONTHS[N-1] == "2026-11"
u = np.array(list(urb.values()))
def level(name):
    """按月对齐；缺月沿用最近一次已公布值，开头缺失记 nan"""
    d = read(name); out = []; last = np.nan
    for m in MONTHS[:N]:
        last = d.get(m, last); out.append(last)
    return np.array(out)
CNY = {2018:(2,16),2019:(2,5),2020:(1,25),2021:(2,12),2022:(2,1),2023:(1,22),2024:(2,10),2025:(1,29),2026:(2,17),2027:(2,6)}
off = {y: (dt.date(y,*md)-dt.date(y,2,4)).days/10 for y, md in CNY.items()}
bar = np.mean(list(off.values()))
def festival(i):                      # 目标月的春节偏移(2月、3月各一个系数)
    y, m = 2018+i//12, i%12+1
    v = off[y]-bar if y in off else 0
    return [v if m == 2 else 0, v if m == 3 else 0]
Z = {"非制造业PMI": level("pmi_nonmfg.csv"), "新出口订单PMI": level("pmi_export.csv"),
     "工业增加值同比": level("industrial_output.csv"), "制造业从业人员PMI": level("pmi_employment.csv"), "春节时点": None}

def season(tr):
    n = len(tr)//12; Y = tr[:n*12].reshape(n, 12); D = Y - Y.mean(1, keepdims=True)
    s = np.median(D, 0); return s - s.mean()
def huber(X, t):
    w = np.ones(len(t))
    for _ in range(30):
        b = np.linalg.lstsq(X*np.sqrt(w)[:, None], t*np.sqrt(w), rcond=None)[0]
        e = t - X@b; sc = 1.4826*np.median(np.abs(e-np.median(e))) + 1e-9
        w = np.minimum(1, 1.345*sc/(np.abs(e)+1e-12))
    return b
def forecast(name, o, h, use):
    tr = u[:o+1]; s = season(tr); x = tr - s[np.arange(o+1) % 12]
    z = Z[name]
    t0 = 0 if z is None else int(np.argmax(~np.isnan(z)))
    t = np.arange(t0, o-h+1)
    cols = [np.ones(len(t)), x[t]]; new = [1.0, x[o]]
    if use:
        if z is None:
            cols += list(np.array([festival(i+h) for i in t]).T); new += festival(o+h)
        else:
            cols.append(z[t]); new.append(z[o])
    b = huber(np.column_stack(cols), x[t+h])
    return float(np.dot(new, b) + s[(o+h) % 12])

def ci(d, block=12, B=5000, seed=1):
    rng = np.random.default_rng(seed); n = len(d); k = int(np.ceil(n/block))
    idx = rng.integers(0, n-block+1, size=(B, k))
    m = d[(idx[:, :, None] + np.arange(block)).reshape(B, -1)[:, :n]].mean(1)
    return np.quantile(m, [.05, .95])
END23 = 71; FIRST = 35
for name in Z:
    F = {(o, h, use): forecast(name, o, h, use) for o in range(FIRST, N-1) for h in range(1, 14) for use in (False, True)
         if o+h < N or o+13 < N}
    print(f"\n== {name} ==")
    for lab, hs in (("年均(2-13)", None), ("1个月", 1), ("3个月", 3), ("6个月", 6), ("12个月", 12)):
        os_, e = [], []
        for o in range(FIRST, N-1):
            if hs is None:
                if o+13 >= N: continue
                e.append([abs(np.mean([F[o, h, use] for h in range(2, 14)]) - u[o+2:o+14].mean()) for use in (False, True)]); last = o+13
            else:
                if o+hs >= N: continue
                e.append([abs(F[o, hs, use] - u[o+hs]) for use in (False, True)]); last = o+hs
            os_.append((o, last))
        e = np.array(e)
        sel = np.array([l <= END23 for _, l in os_]); hold = np.array([o >= END23 for o, _ in os_])
        lo, hi = ci(e[:, 1]-e[:, 0])
        ok = e[sel, 1].mean() < e[sel, 0].mean() and e[hold, 1].mean() < e[hold, 0].mean() and hi < 0
        print(f"{lab:9s} 选型 {e[sel,0].mean():.3f}->{e[sel,1].mean():.3f}  留出 {e[hold,0].mean():.3f}->{e[hold,1].mean():.3f}  "
              f"全部 {e[:,0].mean():.3f}->{e[:,1].mean():.3f}  差值90% [{lo:+.3f},{hi:+.3f}] {'通过' if ok else '不通过'}")
