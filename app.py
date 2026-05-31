import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import time

# =========================
# 页面设置
# =========================
st.set_page_config(
    page_title="中心极限定理实验室",
    layout="wide"
)

st.title("🎲 中心极限定理可视化实验室")

st.markdown("""
观察不同原始分布下，随着样本量 n 的增加，
样本均值分布如何逐渐趋近于正态分布。
""")

# =========================
# 侧边栏：选择分布与参数
# =========================
dist = st.sidebar.selectbox(
    "选择原始分布",
    [
        "Uniform",
        "Exponential",
        "Normal",
        "Gamma",
        "Bimodal",
        "Binomial",
        "Poisson"
    ]
)

n = st.sidebar.slider("样本量 n", 1, 100, 1)
Nsim = st.sidebar.slider("重复抽样次数", 1000, 10000, 5000, 1000)

st.sidebar.markdown("---")
auto_play = st.sidebar.checkbox("🎬 开启自动播放模式")
start_btn = st.sidebar.button("▶️ 开始动画")
stop_btn = st.sidebar.button("⏹ 停止动画")

# 初始化 session state 用于控制动画
if "playing" not in st.session_state:
    st.session_state.playing = False

if start_btn:
    st.session_state.playing = True
if stop_btn:
    st.session_state.playing = False

# =========================
# 生成数据函数（统一修复版）
# =========================
def run_simulation(current_n):
    Npop = 100000

    if dist == "Uniform":
        population = np.random.uniform(0, 1, Npop)
    elif dist == "Exponential":
        population = np.random.exponential(1, Npop)
    elif dist == "Normal":
        population = np.random.normal(0, 1, Npop)
    elif dist == "Gamma":
        population = np.random.gamma(shape=2, scale=1, size=Npop)
    elif dist == "Bimodal":
        population = np.concatenate([
            np.random.normal(-3, 1, Npop//2),
            np.random.normal(3, 1, Npop//2)
        ])
    elif dist == "Binomial":
        population = np.random.binomial(n=20, p=0.5, size=Npop)
    elif dist == "Poisson":
        population = np.random.poisson(lam=5, size=Npop)
    else:
        population = np.random.normal(0, 1, Npop)

    # 抽样并计算均值
    means = np.array([np.mean(np.random.choice(population, current_n, replace=True)) for _ in range(Nsim)])
    return population, means

# =========================
# 绘图区域与动画逻辑
# =========================
placeholder = st.empty()

if auto_play and st.session_state.playing:
    # 动画模式：n 从 1 遍历到 100
    for n_loop in range(1, 101):
        if not st.session_state.playing:
            break

        population, means = run_simulation(n_loop)
        mu = np.mean(population)
        sigma = np.std(population)

        with placeholder.container():
            col1, col2 = st.columns(2)

            with col1:
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.hist(population, bins=30, density=True, color='#1f77b4', alpha=0.7)
                ax.set_title("Population (Original Distribution)", fontsize=12)
                st.pyplot(fig, use_container_width=True)

            with col2:
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.hist(means, bins=30, density=True, color='#ff7f0e', alpha=0.8)
                ax.set_title(f"Sampling Distribution of Mean (n={n_loop})", fontsize=12)
                
                # 叠加理论正态分布曲线
                x = np.linspace(means.min(), means.max(), 500)
                y = norm.pdf(x, mu, sigma/np.sqrt(n_loop))
                ax.plot(x, y, linewidth=2, color='black', label="Normal Approx")
                ax.legend()
                
                st.pyplot(fig, use_container_width=True)

        # 控制动画速度
        time.sleep(0.2)

else:
    # 静态模式：根据滑块当前值作图
    population, means = run_simulation(n)
    mu = np.mean(population)
    sigma = np.std(population)

    with placeholder.container():
        col1, col2 = st.columns(2)

        with col1:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.hist(population, bins=30, density=True, color='#1f77b4', alpha=0.7)
            ax.set_title("Population (Original Distribution)", fontsize=12)
            st.pyplot(fig, use_container_width=True)

        with col2:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.hist(means, bins=30, density=True, color='#ff7f0e', alpha=0.8)
            ax.set_title(f"Sampling Distribution of Mean (n={n})", fontsize=12)
            
            # 叠加理论正态分布曲线
            x = np.linspace(means.min(), means.max(), 500)
            y = norm.pdf(x, mu, sigma/np.sqrt(n))
            ax.plot(x, y, linewidth=2, color='black', label="Normal Approx")
            ax.legend()
            
            st.pyplot(fig, use_container_width=True)

# =========================
# 理论信息展示
# =========================
st.markdown("---")
st.subheader("理论结果")
st.latex(r"\bar X \approx N\left( \mu, \frac{\sigma^2}{n} \right)")

c1, c2, c3 = st.columns(3)
c1.metric("总体均值 μ", f"{mu:.4f}")
c2.metric("总体标准差 σ", f"{sigma:.4f}")
c3.metric("当前显示样本量 n", n if not (auto_play and st.session_state.playing) else "自动变化中")

if n < 5 and not (auto_play and st.session_state.playing):
    st.warning("n 较小，样本均值仍保留较多原始分布特征。")
elif n < 30 and not (auto_play and st.session_state.playing):
    st.info("样本均值开始逐渐向正态分布靠近。")
elif not (auto_play and st.session_state.playing):
    st.success("样本均值已经明显接近正态分布！")