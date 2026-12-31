"""
闭球面 S^n 上 Δu = c(1-e^u) 的数值分支计算代码
核心方法：s 坐标变换 + 振幅参数化 + Newton 延拓

用法：
  python 数值代码.py k1 3 "1,2,5,10,20,30"      # k=1 分支, S^3
  python 数值代码.py k2 6 "1,2,5,10,20"          # k=2 分支, S^6
"""

import numpy as np, pickle, sys, warnings
warnings.filterwarnings('ignore')
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve


# ============================================================
# 1. s 坐标变换
# ============================================================
def r_of_s(s):
    """s = ln tan(r/2) 的逆变换: r = 2 arctan(e^s)"""
    return 2*np.arctan(np.exp(s))


# ============================================================
# 2. k=1 分支求解器（单峰，预设峰在北极）
# ============================================================
class SSolver:
    """u_ss = (n-2)tanh(s) u_s + c(1-e^u)/cosh^2(s) on [-S,S],
    BCs u_s(-S)=0, u_s(S)=0; gauge u(-S)=a; c free."""
    def __init__(self, n, S, N):
        self.n, self.S, self.N = n, S, N
        self.s = np.linspace(-S, S, N+1)
        self.h = 2*S/N
        self.th = np.tanh(self.s)
        self.ch2 = np.cosh(self.s)**2

    def F(self, w):
        u, c = w[:-1], w[-1]
        n, h, N = self.n, self.h, self.N
        e = np.exp(np.clip(u, -50, 50))
        res = np.empty(N+2)
        uss = (u[2:] - 2*u[1:-1] + u[:-2])/h**2
        us  = (u[2:] - u[:-2])/(2*h)
        res[1:N] = uss - (n-2)*self.th[1:N]*us - c*(1.0-e[1:-1])/self.ch2[1:N]
        # 端点鬼点正则性条件 u_s=0
        res[0] = 2*(u[1]-u[0])/h**2 - c*(1.0-e[0])/self.ch2[0]
        res[N] = 2*(u[N-1]-u[N])/h**2 - c*(1.0-e[N])/self.ch2[N]
        res[N+1] = u[0] - self.a  # 振幅约束
        return res

    def solve_a(self, a, u0, c0, maxit=80, tol=1e-10):
        self.a = a
        n, h, N = self.n, self.h, self.N
        w = np.concatenate([u0, [c0]])
        for it in range(maxit):
            u, c = w[:-1], w[-1]
            f = self.F(w)
            nf = np.linalg.norm(f, np.inf)
            if nf < tol: return w, True
            e = np.exp(np.clip(u, -50, 50))
            e[(u>50)|(u<-50)] = 0
            J = sp.lil_matrix((N+2, N+2))
            J[range(1,N), range(0,N-1)] = 1/h**2 + (n-2)*self.th[1:N]/(2*h)
            J[range(1,N), range(1,N)]   = -2/h**2 + c*e[1:-1]/self.ch2[1:N]
            J[range(1,N), range(2,N+1)] = 1/h**2 - (n-2)*self.th[1:N]/(2*h)
            J[0,0] = -2/h**2 + c*e[0]/self.ch2[0]; J[0,1] = 2/h**2
            J[N,N] = -2/h**2 + c*e[N]/self.ch2[N]; J[N,N-1] = 2/h**2
            J[:N+1, N+1] = -(1.0-np.exp(np.clip(u,-50,50)))/self.ch2
            J[N+1, 0] = 1.0
            dw = spsolve(J.tocsr(), -f)
            tt = 1.0
            while tt > 1e-8:
                wn = w + tt*dw
                fN = np.linalg.norm(self.F(wn), np.inf)
                if fN < (1-1e-4)*nf or fN < tol: break
                tt *= 0.5
            w = w + tt*dw
        return w, np.linalg.norm(self.F(w), np.inf) < 1e-7


# ============================================================
# 3. k=2 分支求解器（双极对称，半区间）
# ============================================================
class S2Solver:
    """k=2 symmetric two-spike branch, half-domain s in [-S, 0]:
    pole at s=-S (u_s=0), equator at s=0 (u_s=0 symmetry)."""
    def __init__(self, n, S, N):
        self.n, self.S, self.N = n, S, N
        self.s = np.linspace(-S, 0.0, N+1)
        self.h = S/N
        self.th = np.tanh(self.s)
        self.ch2 = np.cosh(self.s)**2

    def F(self, w):
        u, c = w[:-1], w[-1]
        n, h, N = self.n, self.h, self.N
        e = np.exp(np.clip(u, -50, 50))
        res = np.empty(N+2)
        uss = (u[2:] - 2*u[1:-1] + u[:-2])/h**2
        us  = (u[2:] - u[:-2])/(2*h)
        res[1:N] = uss - (n-2)*self.th[1:N]*us - c*(1.0-e[1:-1])/self.ch2[1:N]
        res[0] = 2*(u[1]-u[0])/h**2 - c*(1.0-e[0])/self.ch2[0]
        res[N] = 2*(u[N-1]-u[N])/h**2 - c*(1.0-e[N])/self.ch2[N]
        res[N+1] = u[0] - self.a
        return res

    def solve_a(self, a, u0, c0, maxit=80, tol=1e-10):
        self.a = a
        n, h, N = self.n, self.h, self.N
        w = np.concatenate([u0, [c0]])
        for it in range(maxit):
            u, c = w[:-1], w[-1]
            f = self.F(w)
            nf = np.linalg.norm(f, np.inf)
            if nf < tol: return w, True
            e = np.exp(np.clip(u, -50, 50))
            e[(u>50)|(u<-50)] = 0
            J = sp.lil_matrix((N+2, N+2))
            J[range(1,N), range(0,N-1)] = 1/h**2 + (n-2)*self.th[1:N]/(2*h)
            J[range(1,N), range(1,N)]   = -2/h**2 + c*e[1:-1]/self.ch2[1:N]
            J[range(1,N), range(2,N+1)] = 1/h**2 - (n-2)*self.th[1:N]/(2*h)
            J[0,0] = -2/h**2 + c*e[0]/self.ch2[0]; J[0,1] = 2/h**2
            J[N,N] = -2/h**2 + c*e[N]/self.ch2[N]; J[N,N-1] = 2/h**2
            J[:N+1, N+1] = -(1.0-np.exp(np.clip(u,-50,50)))/self.ch2
            J[N+1, 0] = 1.0
            dw = spsolve(J.tocsr(), -f)
            tt = 1.0
            while tt > 1e-8:
                wn = w + tt*dw
                fN = np.linalg.norm(self.F(wn), np.inf)
                if fN < (1-1e-4)*nf or fN < tol: break
                tt *= 0.5
            w = w + tt*dw
        return w, np.linalg.norm(self.F(w), np.inf) < 1e-7


# ============================================================
# 4. 分支延拓驱动
# ============================================================
def run_branch(solver_cls, n, a_list, c0, tag, half=False, save_pickle=False):
    """从最小振幅开始，逐步增大 a，用上一步解的平移作初猜。
    大步长自动插值中间步避免跳分支。"""
    out = []
    u_prev, s_prev, c_prev, a_prev = None, None, c0, None

    # 自动加密：相邻 a 差 > 2 时插入中间步
    a_dense = [a_list[0]]
    for i in range(1, len(a_list)):
        a0, a1 = a_list[i-1], a_list[i]
        if a1 - a0 > 2.0:
            n_insert = int(np.ceil((a1 - a0)/1.0))
            a_dense.extend(np.linspace(a0, a1, n_insert+1)[1:-1].tolist())
        a_dense.append(a1)

    for a in a_dense:
        S = a/2 + 10
        sv = solver_cls(n, S, int((2*S if not half else S)/0.02))
        if u_prev is None:
            fr = 0.5*(1 - np.tanh(sv.s + a/2))
            u0 = a*fr - (1.3 if not half else 0.7)*(1-fr)
        else:
            shift = -(a - a_prev)/2
            u0 = np.interp(sv.s - shift, s_prev, u_prev,
                          left=u_prev[0] + (a - a_prev), right=u_prev[-1])
        w, ok = sv.solve_a(a, u0, c_prev)
        resid = np.linalg.norm(sv.F(w), np.inf)
        print("[" + tag + "] a=%6.1f: c=%.6f ok=%s resid=%.1e" % (a, w[-1], ok, resid), flush=True)
        out.append((a, w[-1], w[:-1].copy(), sv.s.copy()))
        u_prev, s_prev, c_prev, a_prev = w[:-1].copy(), sv.s.copy(), w[-1], a

    if save_pickle:
        try:
            pickle.dump(out, open("branch_" + tag + ".pkl", "wb"))
            print("[" + tag + "] saved to branch_" + tag + ".pkl", flush=True)
        except Exception as ex:
            print("[" + tag + "] pickle save failed: " + str(ex), flush=True)
    return out


# ============================================================
# 5. 验证工具
# ============================================================
def verify_against_singular(n, k, a, c, u, s):
    """对比显式奇异解"""
    r = r_of_s(s)
    if k == 1:
        ust = np.log((n-2)/(2*(n-1))) - 2*np.log(np.sin(r/2))
        label = "u*_1"
    else:
        ust = np.log((n-2)/(n-1)) - 2*np.log(np.sin(r))
        label = "u*_2"
    m = r > 1.0
    err = np.abs(u[m] - ust[m]).max()
    print("  a=%s: max|u - %s| (r>1) = %.2e" % (a, label, err))
    return err


def plot_branch(out, n, k):
    """画 bifurcation diagram: c vs a, 并放大显示蛇形"""
    import matplotlib.pyplot as plt
    aa = np.array([r[0] for r in out])
    cc = np.array([r[1] for r in out])
    cstar = k*(n-1) if k >= 1 else None
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    # 左: 全貌
    ax[0].plot(aa, cc, 'o-', ms=4, lw=0.9)
    ax[0].axhline(cstar, color='r', ls='--', lw=1)
    ax[0].set_xlabel('a (amplitude)'); ax[0].set_ylabel('c')
    ax[0].set_title('S^%d, k=%d branch (c* = %d)' % (n, k, cstar))
    ax[0].grid(alpha=0.3)
    # 右: 蛇形放大 (log 尺度看 |c - c*|)
    d = np.abs(cc - cstar)
    m = d > 1e-8
    ax[1].semilogy(aa[m], d[m], 'o-', ms=4, lw=0.9)
    ax[1].set_xlabel('a'); ax[1].set_ylabel('|c - c*|')
    ax[1].set_title('snake oscillation (log scale)')
    ax[1].grid(alpha=0.3)
    plt.tight_layout()
    fname = 'bifurcation_n%d_k%d.png' % (n, k)
    plt.savefig(fname, dpi=150)
    print('figure saved: ' + fname)
    plt.show()


if __name__ == "__main__":
    # ============ 配置：直接改这里 ============
    mode = "k2"          # "k1" 单峰 或 "k2" 双峰对称
    n = 10               # 维数 (S^n)
    # 想看蛇形, 采样要密: 建议步长 <= 1
    a_list = list(np.arange(0.0001, 13, 0.1))   # a = 1, 1.5, 2, ..., 20
    # ==========================================

    if len(sys.argv) > 1:  # 如果有命令行参数就用命令行的
        mode = sys.argv[1]
        n = int(sys.argv[2])
        a_list = [float(x) for x in sys.argv[3].split(",")]

    if mode == "k1":
        c0 = n - 0.5  # 接近分岔点 c1=n
        tag = "n" + str(n) + "k1"
        out = run_branch(SSolver, n, a_list, c0, tag, half=False)
        plot_branch(out, n, 1)
    elif mode == "k2":
        c0 = 2*(n+1) - 1.0  # 接近分岔点 c2=2(n+1)
        tag = "n" + str(n) + "k2"
        out = run_branch(S2Solver, n, a_list, c0, tag, half=True)
        plot_branch(out, n, 2)