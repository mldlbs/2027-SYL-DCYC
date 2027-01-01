"""中国失业率 2027 测算 v2：中位数季节项 + 稳健自回归 + 自助法模拟（非官方、个人研究）

数据见同目录的 urban_unemployment.csv 与 youth_unemployment.csv，来源逐行标注。
用法：python unemployment_model.py
"""
import csv
from pathlib import Path
import numpy as np
rng = np.random.default_rng(2027)

def load(name, first):
    with open(Path(__file__).resolve().parent / name, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    y0, m0 = map(int, first.split("-"))
    for i, r in enumerate(rows):                      # 月份必须连续
        n = m0 - 1 + i
        assert r["month"] == f"{y0 + n//12}-{n%12 + 1:02d}", f"{name}: 月份不连续 {r['month']}"
    # 回测和预测的月份范围写死在脚本里，追加新数据前需要一起改
    assert rows[-1]["month"] == "2026-11", f"{name}: 本版本要求数据截止 2026-11"
    return np.array([float(r["rate"]) for r in rows])

u = load("urban_unemployment.csv", "2018-01")
mon = np.arange(len(u)) % 12
idx = lambda y,m: (y-2018)*12 + m-1

# ---------- 城镇调查失业率 ----------
# v2: 季节项取各年中位数, 自回归用 Huber 加权, 使 2020、2022 年的冲击值不主导系数。
# 残差按中位数居中(不是均值), 冲击残差仍参与抽样, 所以区间保留偏向上行的风险。
def season(y, mo):
    n = len(y)//12
    Y = y[:n*12].reshape(n,12)
    s = np.median(Y - Y.mean(1,keepdims=True), axis=0)
    return s - s.mean()

def fit_ar(x, p, robust=True):
    X = np.column_stack([np.ones(len(x)-p)] + [x[p-k:len(x)-k] for k in range(1,p+1)])
    t = x[p:]; w = np.ones(len(t))
    for _ in range(30 if robust else 1):
        b = np.linalg.lstsq(X*np.sqrt(w)[:,None], t*np.sqrt(w), rcond=None)[0]
        if robust:
            e = t - X@b; sc = 1.4826*np.median(np.abs(e-np.median(e))) + 1e-9
            w = np.minimum(1, 1.345*sc/(np.abs(e)+1e-12))
    e = t - X@b
    return b, e - np.median(e)

def bic(x, p, pmax=4):
    b,e = fit_ar(x[pmax-p:], p, robust=False)
    return len(e)*np.log(np.mean(e**2)) + (p+1)*np.log(len(e))

def sim_headline(train, p, h, N=20000, B=400, robust=True):
    mo = np.arange(len(train))%12
    s = season(train, mo); x = train - s[mo]
    b,e = fit_ar(x,p,robust)
    out = np.empty((N,h)); per = N//B
    for j in range(B):                                       # 参数不确定性: 递归自助法
        xs = list(x[:p])
        for t in range(p,len(x)):
            xs.append(b[0] + sum(b[k]*xs[-k] for k in range(1,p+1)) + rng.choice(e))
        bb,_ = fit_ar(np.array(xs),p,robust)
        if abs(bb[1:].sum()) >= 0.98: bb = b
        hist = np.tile(x[-p:], (per,1))
        for t in range(h):
            new = bb[0] + sum(bb[k]*hist[:,-k] for k in range(1,p+1)) + rng.choice(e,per)
            hist = np.column_stack([hist[:,1:], new])
            out[j*per:(j+1)*per, t] = new + s[(len(train)+t)%12]
    return out, b

bics = {p: bic(u - season(u,mon)[mon], p) for p in (1,2,3,4)}
p = min(bics, key=bics.get)
print("BIC", {k:round(v,1) for k,v in bics.items()}, "-> AR", p)

# 中心值 = 稳健自回归的确定性预测(回测检验的就是它); 区间形状取自模拟(平移到该中心)。
# 不直接用模拟中位数: 冲击残差偏正, 会把中位数系统性抬高。
def point(train, p, h):
    mo = np.arange(len(train))%12; s = season(train, mo); x = train - s[mo]
    b,_ = fit_ar(x,p); xs = list(x)
    for t in range(h): xs.append(b[0] + sum(b[k]*xs[-k] for k in range(1,p+1)))
    return np.array(xs[-h:]) + s[(len(train)+np.arange(h))%12]

def annual_dist(train, p, h, N, B):
    """首月(12月)之后各月均值的预测分布, 以点预测为中心"""
    sim,b = sim_headline(train,p,h,N=N,B=B)
    a = sim[:,1:].mean(1)
    return point(train,p,h)[1:].mean() + a - np.median(a), b

print("\n[回测] 用上年11月及以前的数据预测下一年均值")
print("年  实际  模型(80%区间)        沿用上年  沿用末月  历史均值")
err = {k:[] for k in ("model","prev","last","mean")}; cover=[]
for Y in range(2021,2027):
    cut = idx(Y-1,11)+1; tr = u[:cut]
    end = idx(Y,11 if Y==2026 else 12)+1; act = u[idx(Y,1):end].mean()
    a,_ = annual_dist(tr,p,end-cut,N=8000,B=200)
    med,lo,hi = np.percentile(a,[50,10,90])
    prev, last, mean = tr[-12:].mean(), tr[-1], tr.mean()
    for k,v in zip(err,(med,prev,last,mean)): err[k].append(abs(v-act))
    cover.append(lo-0.005<=act<=hi+0.005)
    print(f"{Y} {act:.2f}  {med:.2f} ({lo:.2f}-{hi:.2f})   {prev:.2f}     {last:.2f}     {mean:.2f}")
print("平均绝对误差", {k:round(float(np.mean(v)),3) for k,v in err.items()}, f"80%区间命中 {sum(cover)}/{len(cover)}")

a,b = annual_dist(u,p,13,N=40000,B=800)
print("\n系数", np.round(b,3))
print("[2027均值] 中心 %.2f  80%%区间 %.2f-%.2f" % tuple(np.percentile(a,[50,10,90])))
print("P(5.1~5.3)=%.0f%%  P(>=5.35)=%.0f%%  P(<5.05)=%.0f%%" % (100*np.mean((a>=5.05)&(a<5.35)),100*np.mean(a>=5.35),100*np.mean(a<5.05)))
a2,_ = annual_dist(np.concatenate([u[:24],u[36:]]),p,13,N=20000,B=400)   # 敏感性: 去掉 2020
print("敏感性(剔除2020): 中心 %.2f 80%% %.2f-%.2f" % tuple(np.percentile(a2,[50,10,90])))

# ---------- 青年失业率 ----------
y = load("youth_unemployment.csv", "2023-12")
d = y[12:]-y[:-12]                                          # 同比差, 2024-12..2026-11

def fit_d(d):
    mu = d.mean(); z = d-mu
    phi = float(np.clip(z[1:]@z[:-1]/(z[:-1]@z[:-1]),0,0.9))
    e = z[1:]-phi*z[:-1]
    return mu,phi,e-e.mean()

def sim_youth(train, h, mode, tau, N=40000):
    dd = train[12:]-train[:-12]; mu,phi,e = fit_d(dd)
    if mode=="naive": m = np.zeros(N)
    elif mode=="drift": m = np.full(N,mu)
    else: m = np.where(rng.random(N)<0.5, 0.0, mu)          # 组合
    m = m + rng.normal(0,tau,N)                             # 年度漂移的不确定性
    path = list(train); prev = np.full(N,dd[-1]); out=np.empty((N,h))
    for t in range(h):
        prev = m + phi*(prev-m) + rng.choice(e,N)
        base = path[len(train)+t-12]
        val = base + prev; path.append(val); out[:,t]=val
    return out,(mu,phi)

yr1, yr2 = d[1:13].mean(), d[13:].mean()                     # 2025 与 2026 的平均同比差
tau = float(np.std([yr1,yr2],ddof=1))
print(f"\n同比差均值: 2025 {yr1:.2f}, 2026 {yr2:.2f}, tau={tau:.2f}")

print("[回测] 只用 2025-11 及以前的数据预测 2025-12..2026-11")
cut=24; act=y[cut:]
for mode in ("naive","drift","mix"):
    s,_ = sim_youth(y[:cut],len(act),mode,tau=0.3)
    med,lo,hi = np.percentile(s,[50,10,90],axis=0)
    print(f"{mode:6s} 月度MAE={np.mean(np.abs(med-act)):.2f}  8月误差={med[8]-act[8]:+.2f}  80%区间命中 {np.sum((act>=lo)&(act<=hi))}/12")

s,(mu,phi) = sim_youth(y,13,"mix",tau=tau)                  # 2026-12..2027-12
print(f"\nmu={mu:.2f} phi={phi:.2f}")
lab=["2026-12"]+[f"2027-{m:02d}" for m in range(1,13)]
for k,l in enumerate(lab):
    print(l, "%.1f (%.1f-%.1f)" % tuple(np.percentile(s[:,k],[50,10,90])))
aug=s[:,8]; avg=s[:,1:].mean(1)
print("[2027均值] %.1f (%.1f-%.1f)" % tuple(np.percentile(avg,[50,10,90])))
print("P(8月 18.2~20.0)=%.0f%%  P(8月>20)=%.0f%%  P(8月<18.2)=%.0f%%" % (100*np.mean((aug>=18.15)&(aug<20.05)),100*np.mean(aug>=20.05),100*np.mean(aug<18.15)))
print("P(2027-03>=17.95)=%.0f%%  P(2026-12 16.2~16.8)=%.0f%%" % (100*np.mean(s[:,3]>=17.95),100*np.mean((s[:,0]>=16.15)&(s[:,0]<16.85))))
for mode in ("naive","drift"):
    s2,_=sim_youth(y,13,mode,tau=tau); print(mode,"8月中位 %.1f" % np.median(s2[:,8]))
