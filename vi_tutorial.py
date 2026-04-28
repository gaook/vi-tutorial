"""
=============================================================================
  变分推断教学程序 (Variational Inference)  —  3D 概率密度曲面可视化
  ──────────────────────────────────────────────────────────────────
  用简单的高斯分布 q(z;λ) 逼近复杂的目标分布 p(z),
  直观展示两种 KL 散度方向的本质差异.

  数学背景:
    变分推断的核心思想:
      给定一个复杂的目标分布 p(z) (如贝叶斯后验),
      选择一个简单的参数族 q(z;λ) (如高斯) 来近似它.
      通过优化参数 λ 使 q 尽可能 "接近" p.

    两种 KL 散度方向:

      反向 KL(q‖p) = E_q[log q(z) − log p(z)]  — "模式寻找" (mode-seeking)
        · 当 p(z)≈0 时, q(z) 也必须≈0 (否则 log(q/p) → +∞)
        · 结果: q 坍缩到 p 的某一个峰上, 宁可漏掉其他峰
        · 这是标准变分推断 (VI) 的选择

      正向 KL(p‖q) = E_p[log p(z) − log q(z)]  — "均值覆盖" (mean-seeking)
        · 当 p(z)>0 时, q(z) 不能太小 (否则 −log q → +∞)
        · 结果: q 张开覆盖 p 的所有峰, 但峰间也有密度
        · 等价于对 p 的样本做最大似然估计

    优化方法:
      反向 KL: 重参数化技巧 z = μ + L·ε, ε∼N(0,I), 蒙特卡洛梯度估计
               loss = −H(q) − E_q[log p(z)]
                    = −Σ log σ_i − mean(log p(μ + L·ε))
      正向 KL: 从 p 预采样, 最大化 E_p[log q(z)] (即最大似然)
               loss = −mean(log q(z_p))

  目标分布: 2D 双峰高斯混合  p(z) = 0.5·N(μ₁,Σ₁) + 0.5·N(μ₂,Σ₂)
  近似分布: 2D 全协方差高斯  q(z; μ, L) = N(μ, LLᵀ)

  3D 可视化面板 (实时动画):
    ① 反向 KL(q‖p) 3D — p(z) 蓝色山脉 + q(z) 红色山丘, 坍缩到一个峰
    ② 正向 KL(p‖q) 3D — p(z) 蓝色山脉 + q(z) 绿色山丘, 覆盖两个峰
    ③ 损失曲线对比      — 两种优化的收敛过程
    ④ 2D 等高线对比     — 俯视图: 两种结果的椭圆叠加

  优化结束后进入交互模式:
    在目标分布上点击设置 q 的初始位置,
    3D 视图展示反向 KL 如何根据起点选择不同的模式坍缩.
=============================================================================
"""

import torch
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Ellipse
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.cm as cm
import platform
import math

# ─── 中文字体配置 ─────────────────────────────────────────────────────────────
if platform.system() == 'Darwin':
    plt.rcParams['font.sans-serif'] = ['STHeiti', 'Songti SC', 'Arial Unicode MS']
elif platform.system() == 'Windows':
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
else:
    plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'Noto Sans CJK SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False  # 正确显示负号


# ─── 超参数 ──────────────────────────────────────────────────────────────────
N_OPT_STEPS = 500        # 优化步数
N_MC_SAMPLES = 300       # 蒙特卡洛采样数 (反向 KL 梯度估计)
N_TARGET_SAMPLES = 5000  # 从 p(z) 预采样数 (正向 KL)
LR_VI = 0.03             # Adam 学习率
VIZ_INTERVAL = 8         # 每隔多少步更新可视化
PLOT_RANGE = 5.5         # 绘图坐标范围 [−R, R]
GRID_3D_RES = 70         # 3D 曲面网格分辨率 (粗网格, 保证流畅)
GRID_2D_RES = 200        # 2D 等高线网格分辨率 (细网格, 保证精度)
VIEW_ELEV = 30           # 3D 视角仰角
VIEW_AZIM = -55          # 3D 视角方位角

# ─── 目标分布: 双峰高斯混合 ───────────────────────────────────────────────────
TARGET_MEANS = [
    torch.tensor([-2.5, 0.0]),
    torch.tensor([2.5, 0.0]),
]
TARGET_COVS = [
    torch.tensor([[0.7, 0.2], [0.2, 0.5]]),   # 左峰: 略倾斜
    torch.tensor([[0.5, -0.2], [-0.2, 0.7]]),  # 右峰: 反向倾斜
]
TARGET_WEIGHTS = torch.tensor([0.5, 0.5])

# ─── q 的初始参数 ────────────────────────────────────────────────────────────
INIT_MU = [0.5, 2.0]     # 初始均值 (偏离中心, 打破对称性)
INIT_LOG_STD = 0.7        # 初始 log 标准差 (较宽的起始分布)


# =============================================================================
# 1. 概率分布辅助函数
# =============================================================================

def log_prob_gaussian_2d(z, mu, cov):
    """
    2D 高斯对数概率密度
    ────────────────────
    log N(z; μ, Σ) = −½ [(z−μ)ᵀΣ⁻¹(z−μ) + log|Σ| + 2·log(2π)]

    参数:
        z   — (N, 2) 评估点
        mu  — (2,) 均值
        cov — (2, 2) 协方差矩阵
    返回:
        (N,) 对数概率密度
    """
    diff = z - mu
    cov_inv = torch.linalg.inv(cov)
    log_det = torch.logdet(cov)
    mahal = (diff @ cov_inv * diff).sum(-1)
    return -0.5 * (2 * math.log(2 * math.pi) + log_det + mahal)


def log_prob_target(z):
    """
    目标混合分布的对数概率密度 log p(z)
    ─────────────────────────────────────
    p(z) = Σ_k w_k · N(z; μ_k, Σ_k)
    log p(z) = logsumexp_k [log w_k + log N(z; μ_k, Σ_k)]
    """
    log_components = []
    for k in range(len(TARGET_WEIGHTS)):
        log_pk = log_prob_gaussian_2d(z, TARGET_MEANS[k], TARGET_COVS[k])
        log_components.append(log_pk + torch.log(TARGET_WEIGHTS[k]))
    return torch.logsumexp(torch.stack(log_components, dim=0), dim=0)


def sample_target(n):
    """从目标分布 p(z) 采样 n 个点"""
    ks = torch.multinomial(TARGET_WEIGHTS, n, replacement=True)
    samples = torch.zeros(n, 2)
    for i, (mu, cov) in enumerate(zip(TARGET_MEANS, TARGET_COVS)):
        mask = ks == i
        n_i = mask.sum().item()
        if n_i > 0:
            L = torch.linalg.cholesky(cov)
            samples[mask] = mu + torch.randn(n_i, 2) @ L.T
    return samples


def compute_density_grid(grid_x, grid_y):
    """在网格上计算目标分布密度 p(z) (torch → numpy)"""
    flat = torch.stack([
        torch.tensor(grid_x.ravel(), dtype=torch.float32),
        torch.tensor(grid_y.ravel(), dtype=torch.float32),
    ], dim=1)
    with torch.no_grad():
        log_p = log_prob_target(flat)
    return torch.exp(log_p).numpy().reshape(grid_x.shape)


def gaussian_density_grid(grid_x, grid_y, mu_np, cov_np):
    """
    在网格上计算高斯 q(z) 的密度 (纯 numpy, 用于 3D 曲面)
    ────────────────────────────────────────────────────────
    N(z; μ, Σ) = exp(−½ (z−μ)ᵀΣ⁻¹(z−μ)) / (2π·√|Σ|)
    """
    pos = np.stack([grid_x, grid_y], axis=-1)       # (H, W, 2)
    diff = pos - mu_np                               # (H, W, 2)
    cov_inv = np.linalg.inv(cov_np)
    det = np.linalg.det(cov_np)
    mahal = np.einsum('...i,ij,...j->...', diff, cov_inv, diff)
    return np.exp(-0.5 * mahal) / (2 * np.pi * np.sqrt(max(det, 1e-10)))


def ellipse_from_cov(mu_np, cov_np, n_std=2, **kwargs):
    """从均值和协方差矩阵创建 matplotlib 椭圆"""
    eigvals, eigvecs = np.linalg.eigh(cov_np)
    order = eigvals.argsort()[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    angle = np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))
    width = 2 * n_std * np.sqrt(max(eigvals[0], 1e-8))
    height = 2 * n_std * np.sqrt(max(eigvals[1], 1e-8))
    return Ellipse(mu_np, width, height, angle=angle, **kwargs)


# =============================================================================
# 2. 变分推断优化
# =============================================================================

def init_q_params(init_mu=None):
    """
    初始化 q(z) = N(μ, LLᵀ) 的可优化参数
    ──────────────────────────────────────
    参数化: L = [[exp(log_d₀), 0], [off, exp(log_d₁)]]
    则 Σ = LLᵀ 自动保证正定.
    """
    if init_mu is None:
        init_mu = INIT_MU
    mu = torch.tensor(init_mu, dtype=torch.float32, requires_grad=True)
    log_diag = torch.tensor([INIT_LOG_STD, INIT_LOG_STD], requires_grad=True)
    off_diag = torch.tensor([0.0], requires_grad=True)
    return mu, log_diag, off_diag


def get_q_numpy(mu, log_diag, off_diag):
    """提取 q 的参数为 numpy (用于可视化)"""
    with torch.no_grad():
        mu_np = mu.detach().numpy().copy()
        d0 = math.exp(log_diag[0].item())
        d1 = math.exp(log_diag[1].item())
        l10 = off_diag[0].item()
        L = np.array([[d0, 0], [l10, d1]])
        cov_np = L @ L.T
    return mu_np, cov_np


def reverse_kl_loss(mu, log_diag, off_diag):
    """
    反向 KL(q‖p) 的损失函数
    ─────────────────────────
    KL(q‖p) = −H(q) − E_q[log p(z)]

    利用重参数化技巧 z = μ + L·ε 使梯度可通过采样传播:
      loss = −Σ log_diag_i − mean_ε(log p(μ + L·ε))

    第一项 −Σ log_diag_i 是高斯熵的核心项 (鼓励 q 不要坍缩为点),
    第二项 −E_q[log p] 拉 q 向 p 密度高的区域.
    """
    d0 = torch.exp(log_diag[0])
    d1 = torch.exp(log_diag[1])
    l10 = off_diag[0]

    # 重参数化采样: z = μ + L·ε,  ε ∼ N(0, I)
    eps = torch.randn(N_MC_SAMPLES, 2)
    z = torch.stack([
        mu[0] + eps[:, 0] * d0,
        mu[1] + eps[:, 0] * l10 + eps[:, 1] * d1,
    ], dim=1)

    neg_entropy = -log_diag.sum()
    neg_expected_log_p = -log_prob_target(z).mean()
    return neg_entropy + neg_expected_log_p


def forward_kl_loss(mu, log_diag, off_diag, z_samples):
    """
    正向 KL(p‖q) 的损失函数
    ─────────────────────────
    KL(p‖q) = const − E_p[log q(z)]

    最小化 loss = −E_p[log q(z)] = −mean(log N(z_p; μ, Σ))
    等价于对 p 的样本做高斯最大似然估计.
    z_samples 是预先从 p 采好的样本.
    """
    d0 = torch.exp(log_diag[0])
    d1 = torch.exp(log_diag[1])
    l10 = off_diag[0]

    # 协方差 Σ = LLᵀ 的元素
    s00 = d0 * d0
    s01 = d0 * l10
    s11 = l10 * l10 + d1 * d1
    det = s00 * s11 - s01 * s01

    # Σ⁻¹ 的元素 (2×2 逆矩阵公式)
    inv00 = s11 / det
    inv01 = -s01 / det
    inv11 = s00 / det

    # Mahalanobis 距离: (z−μ)ᵀ Σ⁻¹ (z−μ)
    diff = z_samples - mu
    mahal = (diff[:, 0] ** 2 * inv00
             + 2 * diff[:, 0] * diff[:, 1] * inv01
             + diff[:, 1] ** 2 * inv11)

    # log q(z) = −½ [mahal + log|Σ| + 2·log(2π)]
    log_q = -0.5 * (2 * math.log(2 * math.pi) + torch.log(det) + mahal)
    return -log_q.mean()


# =============================================================================
# 3. 可视化函数 (3D 曲面 + 2D 等高线)
# =============================================================================

def setup_figure():
    """
    创建 4 面板可视化窗口 (2×2 gridspec 布局)
    ─────────────────────────────────────────────
    上排两个 3D 曲面图, 下排损失曲线 + 2D 等高线对比
    """
    fig = plt.figure(figsize=(16, 14))
    fig.suptitle('变分推断教学 — 3D 概率密度曲面可视化',
                 fontsize=16, fontweight='bold')
    gs = gridspec.GridSpec(2, 2, hspace=0.25, wspace=0.22,
                           top=0.92, bottom=0.06, left=0.05, right=0.97)

    ax_rev  = fig.add_subplot(gs[0, 0], projection='3d')  # ① 反向 KL 3D
    ax_fwd  = fig.add_subplot(gs[0, 1], projection='3d')  # ② 正向 KL 3D
    ax_loss = fig.add_subplot(gs[1, 0])                    # ③ 损失曲线
    ax_cmp  = fig.add_subplot(gs[1, 1])                    # ④ 2D 对比

    plt.ion()
    fig.show()
    return fig, ax_rev, ax_fwd, ax_loss, ax_cmp


def draw_3d_scene(ax, gx3d, gy3d, p_surf, q_surf, q_color, title,
                  step, loss_val):
    """
    绘制一个 3D 场景: p(z) 蓝色山脉 + q(z) 彩色山丘
    ───────────────────────────────────────────────────
    p(z) 用半透明曲面表示目标分布的"地形",
    q(z) 用实体曲面表示近似分布如何 "贴合" 目标.
    底面投影 p(z) 的等高线作为参考.
    """
    ax.clear()
    R = PLOT_RANGE

    # ── 底面: p(z) 等高线投影 (z=0 平面) ──
    ax.contourf(gx3d, gy3d, p_surf, levels=15, cmap='Blues',
                alpha=0.3, zdir='z', offset=0)

    # ── p(z): 蓝色半透明山脉 ──
    p_colors = cm.Blues(p_surf / (p_surf.max() + 1e-10))
    p_colors[..., 3] = 0.25  # 统一半透明
    ax.plot_surface(gx3d, gy3d, p_surf, facecolors=p_colors,
                    rstride=2, cstride=2, linewidth=0, shade=False)

    # ── q(z): 实体彩色山丘 ──
    if q_color == 'red':
        q_cmap = cm.Reds
    else:
        q_cmap = cm.Greens
    q_colors = q_cmap(q_surf / (q_surf.max() + 1e-10))
    q_colors[..., 3] = 0.75
    ax.plot_surface(gx3d, gy3d, q_surf, facecolors=q_colors,
                    rstride=2, cstride=2, linewidth=0, shade=True)

    # ── 视角和标签 ──
    ax.set_xlim(-R, R)
    ax.set_ylim(-R, R)
    z_max = max(p_surf.max(), q_surf.max()) * 1.15
    ax.set_zlim(0, z_max)
    ax.set_xlabel('z₁', fontsize=9, labelpad=2)
    ax.set_ylabel('z₂', fontsize=9, labelpad=2)
    ax.set_zlabel('密度', fontsize=9, labelpad=2)
    ax.set_title(f'{title}\n步骤 {step}  损失: {loss_val:.3f}', fontsize=11)
    ax.view_init(elev=VIEW_ELEV, azim=VIEW_AZIM)
    ax.tick_params(labelsize=7)


def draw_losses(ax, steps, rev_losses, fwd_losses):
    """面板③: 两种 KL 的损失曲线"""
    ax.clear()
    ax.plot(steps, rev_losses, 'r-', linewidth=2,
            label='反向 KL(q‖p)', alpha=0.8)
    ax.plot(steps, fwd_losses, 'g-', linewidth=2,
            label='正向 KL(p‖q)', alpha=0.8)
    ax.set_xlabel('优化步数')
    ax.set_ylabel('损失')
    ax.set_title('③ 损失曲线对比')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)


def draw_2d_comparison(ax, gx2d, gy2d, density_2d,
                       rev_mu, rev_cov, fwd_mu, fwd_cov,
                       rev_traj, fwd_traj):
    """面板④: 2D 等高线俯视图 + 两种结果的椭圆和轨迹"""
    ax.clear()
    R = PLOT_RANGE

    # 等高线底图
    ax.contourf(gx2d, gy2d, density_2d, levels=30, cmap='Blues', alpha=0.5)
    ax.contour(gx2d, gy2d, density_2d, levels=8,
               colors='steelblue', alpha=0.4, linewidths=0.5)

    # 峰中心
    for m in TARGET_MEANS:
        ax.plot(m[0].item(), m[1].item(), 'k+',
                markersize=12, markeredgewidth=2, alpha=0.3)

    # 反向 KL 轨迹 + 椭圆 (红色)
    if len(rev_traj) > 1:
        t = np.array(rev_traj)
        ax.plot(t[:, 0], t[:, 1], '-', color='red', alpha=0.4, linewidth=1.5)
        ax.plot(t[-1, 0], t[-1, 1], 'o', color='red', markersize=6)
    for ns, a in [(1, 0.7), (2, 0.35)]:
        ell = ellipse_from_cov(rev_mu, rev_cov, n_std=ns,
                               fill=False, edgecolor='red',
                               linewidth=2.5, alpha=a, linestyle='-')
        ax.add_patch(ell)

    # 正向 KL 轨迹 + 椭圆 (绿色)
    if len(fwd_traj) > 1:
        t = np.array(fwd_traj)
        ax.plot(t[:, 0], t[:, 1], '-', color='green', alpha=0.4, linewidth=1.5)
        ax.plot(t[-1, 0], t[-1, 1], 'o', color='green', markersize=6)
    for ns, a in [(1, 0.7), (2, 0.35)]:
        ell = ellipse_from_cov(fwd_mu, fwd_cov, n_std=ns,
                               fill=False, edgecolor='green',
                               linewidth=2.5, alpha=a, linestyle='--')
        ax.add_patch(ell)

    ax.plot([], [], 'r-', linewidth=2.5, label='反向 KL (模式寻找)')
    ax.plot([], [], 'g--', linewidth=2.5, label='正向 KL (均值覆盖)')
    ax.legend(fontsize=8, loc='upper right')
    ax.set_xlim(-R, R)
    ax.set_ylim(-R, R)
    ax.set_aspect('equal')
    ax.set_xlabel('z₁')
    ax.set_ylabel('z₂')
    ax.set_title('④ 俯视对比: 红=选一个峰  绿=覆盖两峰')


# =============================================================================
# 4. 交互模式 (2D 点击 + 3D 结果)
# =============================================================================

def interactive_mode(gx3d, gy3d, p_surf_3d, gx2d, gy2d, density_2d):
    """
    交互模式: 点击 → 设置 q 的初始均值 → 运行反向 KL → 3D 展示结果
    ──────────────────────────────────────────────────────────────────
    左面板: 2D 等高线 (用于点击), 积累所有历史轨迹
    右面板: 3D 曲面 (p 蓝色 + 收敛后的 q 红色)
    """
    print("\n" + "=" * 60)
    print("  进入交互模式: 在左图点击设置 q 的初始均值")
    print("  观察反向 KL(q‖p) 如何根据起点选择不同的模式")
    print("  右图 3D 展示最终 q 贴合在 p 上的效果")
    print("  关闭窗口退出")
    print("=" * 60)

    fig = plt.figure(figsize=(16, 7))
    gs = gridspec.GridSpec(1, 2, wspace=0.15, left=0.05, right=0.97)
    ax_click = fig.add_subplot(gs[0, 0])
    ax_3d    = fig.add_subplot(gs[0, 1], projection='3d')

    fig.suptitle('交互模式: 点击 → 反向 KL 优化 → 3D 查看模式坍缩',
                 fontsize=14, fontweight='bold')

    R = PLOT_RANGE

    # 左面板初始化
    ax_click.contourf(gx2d, gy2d, density_2d, levels=30,
                      cmap='Blues', alpha=0.5)
    ax_click.contour(gx2d, gy2d, density_2d, levels=8,
                     colors='steelblue', alpha=0.4, linewidths=0.5)
    for m in TARGET_MEANS:
        ax_click.plot(m[0].item(), m[1].item(), 'k+',
                      markersize=12, markeredgewidth=2, alpha=0.3)
    ax_click.set_xlim(-R, R)
    ax_click.set_ylim(-R, R)
    ax_click.set_aspect('equal')
    ax_click.set_title('点击此处设置 q 的初始位置')
    ax_click.set_xlabel('z₁')
    ax_click.set_ylabel('z₂')

    # 右面板: 先显示 p(z) 3D
    p_colors = cm.Blues(p_surf_3d / (p_surf_3d.max() + 1e-10))
    p_colors[..., 3] = 0.3
    ax_3d.plot_surface(gx3d, gy3d, p_surf_3d, facecolors=p_colors,
                       rstride=2, cstride=2, linewidth=0, shade=False)
    ax_3d.set_xlim(-R, R)
    ax_3d.set_ylim(-R, R)
    ax_3d.set_zlim(0, p_surf_3d.max() * 1.15)
    ax_3d.set_xlabel('z₁', fontsize=9)
    ax_3d.set_ylabel('z₂', fontsize=9)
    ax_3d.set_zlabel('密度', fontsize=9)
    ax_3d.set_title('3D 结果 (点击左图开始)')
    ax_3d.view_init(elev=VIEW_ELEV, azim=VIEW_AZIM)

    all_trajectories = []
    colors_list = plt.cm.tab10(np.linspace(0, 1, 10))

    def on_click(event):
        if event.inaxes != ax_click:
            return
        init_mu = [event.xdata, event.ydata]
        print(f"  初始位置: ({init_mu[0]:.2f}, {init_mu[1]:.2f}), 优化中...")

        # 运行反向 KL 优化
        mu, log_diag, off_diag = init_q_params(init_mu)
        optimizer = torch.optim.Adam([mu, log_diag, off_diag], lr=LR_VI)
        trajectory = [mu.detach().numpy().copy()]

        for _ in range(300):
            optimizer.zero_grad()
            loss = reverse_kl_loss(mu, log_diag, off_diag)
            loss.backward()
            optimizer.step()
            trajectory.append(mu.detach().numpy().copy())

        mu_final, cov_final = get_q_numpy(mu, log_diag, off_diag)
        all_trajectories.append((trajectory, mu_final, cov_final))

        # ── 重绘左面板 (累积轨迹) ──
        ax_click.clear()
        ax_click.contourf(gx2d, gy2d, density_2d, levels=30,
                          cmap='Blues', alpha=0.5)
        ax_click.contour(gx2d, gy2d, density_2d, levels=8,
                         colors='steelblue', alpha=0.4, linewidths=0.5)
        for m in TARGET_MEANS:
            ax_click.plot(m[0].item(), m[1].item(), 'k+',
                          markersize=12, markeredgewidth=2, alpha=0.3)

        for idx, (traj, mu_f, cov_f) in enumerate(all_trajectories):
            c = colors_list[idx % len(colors_list)]
            traj_arr = np.array(traj)
            ax_click.plot(traj_arr[:, 0], traj_arr[:, 1], '-',
                          color=c, alpha=0.6, linewidth=1.5)
            ax_click.plot(traj_arr[0, 0], traj_arr[0, 1], 's',
                          color=c, markersize=8)
            ax_click.plot(traj_arr[-1, 0], traj_arr[-1, 1], 'o',
                          color=c, markersize=8)
            ell = ellipse_from_cov(mu_f, cov_f, n_std=2,
                                   fill=False, edgecolor=c, linewidth=2)
            ax_click.add_patch(ell)

        ax_click.set_xlim(-R, R)
        ax_click.set_ylim(-R, R)
        ax_click.set_aspect('equal')
        ax_click.set_title(f'点击此处 (已运行 {len(all_trajectories)} 次)')
        ax_click.set_xlabel('z₁')
        ax_click.set_ylabel('z₂')

        # ── 重绘右面板 3D (p + 最新 q) ──
        ax_3d.clear()
        ax_3d.contourf(gx3d, gy3d, p_surf_3d, levels=15, cmap='Blues',
                       alpha=0.3, zdir='z', offset=0)
        p_c = cm.Blues(p_surf_3d / (p_surf_3d.max() + 1e-10))
        p_c[..., 3] = 0.25
        ax_3d.plot_surface(gx3d, gy3d, p_surf_3d, facecolors=p_c,
                           rstride=2, cstride=2, linewidth=0, shade=False)

        q_surf = gaussian_density_grid(gx3d, gy3d, mu_final, cov_final)
        q_c = cm.Reds(q_surf / (q_surf.max() + 1e-10))
        q_c[..., 3] = 0.75
        ax_3d.plot_surface(gx3d, gy3d, q_surf, facecolors=q_c,
                           rstride=2, cstride=2, linewidth=0, shade=True)

        z_max = max(p_surf_3d.max(), q_surf.max()) * 1.15
        ax_3d.set_xlim(-R, R)
        ax_3d.set_ylim(-R, R)
        ax_3d.set_zlim(0, z_max)
        ax_3d.set_xlabel('z₁', fontsize=9)
        ax_3d.set_ylabel('z₂', fontsize=9)
        ax_3d.set_zlabel('密度', fontsize=9)
        ax_3d.set_title(
            f'3D: q 坍缩到 μ=({mu_final[0]:.2f}, {mu_final[1]:.2f})')
        ax_3d.view_init(elev=VIEW_ELEV, azim=VIEW_AZIM)

        fig.canvas.draw_idle()
        print(f"  -> 收敛到 μ=({mu_final[0]:.2f}, {mu_final[1]:.2f})")

    fig.canvas.mpl_connect('button_press_event', on_click)
    plt.ioff()
    plt.show()


# =============================================================================
# 5. 主程序
# =============================================================================

def main():
    print("=" * 60)
    print("  变分推断 (Variational Inference) 教学程序")
    print("  ─────────────────────────────────────────")
    print("  目标: 用简单高斯 q 逼近双峰混合分布 p")
    print("  对比: 反向 KL(q‖p) 模式寻找 vs 正向 KL(p‖q) 均值覆盖")
    print("  可视化: 3D 概率密度曲面 + 2D 等高线")
    print("=" * 60)
    print()

    # ── 预计算网格 ──
    # 3D 粗网格 (渲染性能)
    g1d_3d = np.linspace(-PLOT_RANGE, PLOT_RANGE, GRID_3D_RES)
    gx3d, gy3d = np.meshgrid(g1d_3d, g1d_3d)
    print(f"计算 3D 密度网格 ({GRID_3D_RES}×{GRID_3D_RES})...")
    p_surf_3d = compute_density_grid(gx3d, gy3d)

    # 2D 细网格 (等高线精度)
    g1d_2d = np.linspace(-PLOT_RANGE, PLOT_RANGE, GRID_2D_RES)
    gx2d, gy2d = np.meshgrid(g1d_2d, g1d_2d)
    print(f"计算 2D 密度网格 ({GRID_2D_RES}×{GRID_2D_RES})...")
    density_2d = compute_density_grid(gx2d, gy2d)

    # ── 正向 KL 用的预采样 ──
    z_target_samples = sample_target(N_TARGET_SAMPLES)
    print(f"从 p(z) 预采样 {N_TARGET_SAMPLES} 个点 (正向 KL 用)")

    # ── 初始化两组 q 参数 (相同起点, 不同 KL 方向) ──
    rev_mu, rev_ld, rev_od = init_q_params()
    fwd_mu, fwd_ld, fwd_od = init_q_params()

    rev_opt = torch.optim.Adam([rev_mu, rev_ld, rev_od], lr=LR_VI)
    fwd_opt = torch.optim.Adam([fwd_mu, fwd_ld, fwd_od], lr=LR_VI)

    # ── 可视化初始化 ──
    fig, ax_rev, ax_fwd, ax_loss, ax_cmp = setup_figure()

    steps_hist = []
    rev_loss_hist = []
    fwd_loss_hist = []
    rev_traj = []
    fwd_traj = []

    print(f"\n开始同时优化两种 KL ({N_OPT_STEPS} 步)...\n")

    # ── 同时优化两种 KL, 实时 3D 动画 ──
    for step in range(1, N_OPT_STEPS + 1):

        # 反向 KL 一步
        rev_opt.zero_grad()
        loss_rev = reverse_kl_loss(rev_mu, rev_ld, rev_od)
        loss_rev.backward()
        rev_opt.step()

        # 正向 KL 一步
        fwd_opt.zero_grad()
        loss_fwd = forward_kl_loss(fwd_mu, fwd_ld, fwd_od, z_target_samples)
        loss_fwd.backward()
        fwd_opt.step()

        # 记录轨迹
        rev_mu_np, rev_cov_np = get_q_numpy(rev_mu, rev_ld, rev_od)
        fwd_mu_np, fwd_cov_np = get_q_numpy(fwd_mu, fwd_ld, fwd_od)
        rev_traj.append(rev_mu_np)
        fwd_traj.append(fwd_mu_np)

        # 更新可视化
        if step % VIZ_INTERVAL == 0 or step == 1:
            steps_hist.append(step)
            rev_loss_hist.append(loss_rev.item())
            fwd_loss_hist.append(loss_fwd.item())

            # q(z) 密度曲面
            rev_q_surf = gaussian_density_grid(gx3d, gy3d,
                                               rev_mu_np, rev_cov_np)
            fwd_q_surf = gaussian_density_grid(gx3d, gy3d,
                                               fwd_mu_np, fwd_cov_np)

            # ① 反向 KL 3D
            draw_3d_scene(ax_rev, gx3d, gy3d, p_surf_3d, rev_q_surf,
                          'red', '① 反向 KL(q‖p) — 模式寻找',
                          step, loss_rev.item())

            # ② 正向 KL 3D
            draw_3d_scene(ax_fwd, gx3d, gy3d, p_surf_3d, fwd_q_surf,
                          'green', '② 正向 KL(p‖q) — 均值覆盖',
                          step, loss_fwd.item())

            # ③ 损失曲线
            draw_losses(ax_loss, steps_hist, rev_loss_hist, fwd_loss_hist)

            # ④ 2D 等高线对比
            draw_2d_comparison(ax_cmp, gx2d, gy2d, density_2d,
                               rev_mu_np, rev_cov_np,
                               fwd_mu_np, fwd_cov_np,
                               rev_traj, fwd_traj)

            fig.canvas.draw()
            fig.canvas.flush_events()
            plt.pause(0.01)

        if step % 100 == 0:
            print(f"步骤 {step:4d}/{N_OPT_STEPS}  |  "
                  f"反向KL损失: {loss_rev.item():.4f}  "
                  f"正向KL损失: {loss_fwd.item():.4f}")

    # ── 最终结果 ──
    print("\n优化完成!")
    print(f"  反向 KL: μ = ({rev_mu_np[0]:.2f}, {rev_mu_np[1]:.2f})")
    print(f"           <- 坍缩到一个峰 (模式寻找)")
    print(f"  正向 KL: μ = ({fwd_mu_np[0]:.2f}, {fwd_mu_np[1]:.2f})")
    print(f"           <- 覆盖两个峰 (均值覆盖)")
    plt.ioff()

    # ── 进入交互模式 ──
    interactive_mode(gx3d, gy3d, p_surf_3d, gx2d, gy2d, density_2d)


if __name__ == '__main__':
    main()
