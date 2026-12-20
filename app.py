import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

st.set_page_config(page_title="道路占有率与通行流量模型分析", layout="wide")
st.title("道路占有率与通行流量模型分析")
st.caption("基于检测站 404907 的 54 组占有率分箱均值；三种模型采用原始流量尺度、等权最小二乘拟合。")

@st.cache_data
def load_data():
    return pd.read_csv("data/traffic_main_54.csv")

df = load_data()
o = df["occupancy"].to_numpy(dtype=float)
q = df["flow_vph"].to_numpy(dtype=float)

def m1(x, a, b):
    return a*x - b*x**2

def m2(x, c, d):
    return c*x*np.exp(-d*x)

def m3(x, c, d, p):
    return c*x**p*np.exp(-d*x)

models = {
    "M1（二次多项式）": (m1, [10000, 15000]),
    "M2（指数模型）": (m2, [30000, 30]),
    "M3（幂指数模型）": (m3, [30000, 30, 1]),
}
fits, rows = {}, []
for name, (fn, initial) in models.items():
    fit = least_squares(lambda par: fn(o, *par)-q, initial,
                        bounds=(1e-12, np.inf), max_nfev=100000)
    pred = fn(o, *fit.x)
    residual = pred-q
    rmse = float(np.sqrt(np.mean(residual**2)))
    r2 = float(1-np.sum(residual**2)/np.sum((q-q.mean())**2))
    if name.startswith("M1"):
        peak_o = fit.x[0]/(2*fit.x[1])
    elif name.startswith("M2"):
        peak_o = 1/fit.x[1]
    else:
        peak_o = fit.x[2]/fit.x[1]
    peak_q = float(fn(np.array([peak_o]), *fit.x)[0])
    fits[name] = (fn, fit.x, residual)
    rows.append({"模型": name, "RMSE": rmse, "R²": r2,
                 "峰值占有率": peak_o, "模型峰值流量（veh/h）": peak_q,
                 "参数": ", ".join(f"{v:.6g}" for v in fit.x)})

metrics = pd.DataFrame(rows)
c1, c2, c3 = st.columns(3)
c1.metric("数据组数", f"{len(df)}")
c2.metric("占有率范围", f"{o.min():.3f}–{o.max():.3f}")
c3.metric("样本最大分箱均值", f"{q.max():.1f} veh/h")

st.subheader("模型拟合比较")
st.dataframe(metrics, use_container_width=True, hide_index=True)
x = np.linspace(o.min(), o.max(), 500)
fig, ax = plt.subplots(figsize=(10, 5.5))
ax.scatter(o*100, q, s=28, alpha=.75, label="54组分箱均值")
for name, (fn, pars, _) in fits.items():
    ax.plot(x*100, fn(x, *pars), linewidth=2, label=name)
ax.set_xlabel("道路占有率（%）")
ax.set_ylabel("等效小时流量（veh/h）")
ax.grid(alpha=.25)
ax.legend()
st.pyplot(fig)
plt.close(fig)

st.subheader("残差分析")
fig2, ax2 = plt.subplots(figsize=(10, 4.5))
for name, (_, _, residual) in fits.items():
    ax2.plot(o*100, residual, marker="o", linewidth=1, label=name)
ax2.axhline(0, color="black", linewidth=1)
ax2.set_xlabel("道路占有率（%）")
ax2.set_ylabel("拟合残差（veh/h）")
ax2.grid(alpha=.25)
ax2.legend()
st.pyplot(fig2)
plt.close(fig2)

st.subheader("模型峰值解释")
st.write("M2 的理论峰值占有率为 1/d；M3 的理论峰值占有率为 p/d。二次模型 M1 的峰值占有率为 a/(2b)。这些是拟合曲线的数学峰值，不应直接等同于道路实际通行能力或拥堵阈值。")
best = metrics.sort_values("RMSE").iloc[0]
st.info(f"按 RMSE 排序，当前数据中误差最小的是：{best['模型']}（RMSE={best['RMSE']:.3f}）。仍需结合模型复杂度与交通机理解释，不宜只凭单一指标下结论。")

st.subheader("原始数据")
st.dataframe(df, use_container_width=True, hide_index=True)
st.download_button("下载原始数据 CSV", df.to_csv(index=False).encode("utf-8-sig"),
                   file_name="traffic_main_54.csv", mime="text/csv")
