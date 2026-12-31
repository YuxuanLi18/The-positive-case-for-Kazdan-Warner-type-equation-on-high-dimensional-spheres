"""闭球面 S^n 上 Delta u = c(1-exp(u)) 的正/负振幅分支。

保留原来的 s 坐标、中心差分、鬼点边界和振幅约束。
正负两侧分别从小振幅延拓，不经过 a=0 的退化系统。

python sphere_branches_signed.py k2 10 "-1,-0.5,-0.1,0,0.1,0.5,1"
python sphere_branches_signed.py k2 3 "-2,-1,-0.5,-0.1" --no-show

必需：numpy；推荐：scipy（稀疏求解）、matplotlib（画图）。
没有 scipy 时使用带检查的三对角 Schur 补求解；没有 matplotlib 时仍输出 CSV。
注意 n 是球面 S^n 的维数，对应论文中的 N-1。
"""

from pathlib import Path
import argparse
import csv
import math
import pickle
import sys
import warnings
import numpy as np

try:
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve, MatrixRankWarning
except ImportError:
    sp = None


def r_of_s(s):
    return 2 * np.arctan(np.exp(s))


def _tridiagonal(lower, diagonal, upper, rhs):
    """同时求解两个右端；不改变输入数组。"""
    d = diagonal.copy()
    b = rhs.copy()
    for i in range(1, len(d)):
        scale = max(1.0, abs(diagonal[i-1]), abs(upper[i-1]))
        if abs(d[i-1]) < 1e-14 * scale:
            raise np.linalg.LinAlgError('small tridiagonal pivot')
        mult = lower[i-1] / d[i-1]
        d[i] -= mult * upper[i-1]
        b[i] -= mult * b[i-1]
    if abs(d[-1]) < 1e-14 * max(1.0, abs(diagonal[-1])):
        raise np.linalg.LinAlgError('small final pivot')
    x = np.empty_like(b)
    x[-1] = b[-1] / d[-1]
    for i in range(len(d)-2, -1, -1):
        x[i] = (b[i] - upper[i] * x[i+1]) / d[i]
    return x


def _bordered_solve(lower, diagonal, upper, column, rhs):
    """Jacobian 最后一行为 [1,0,...,0]，最后一列是对 c 的导数。"""
    size = len(diagonal)
    if sp is not None:
        tri = sp.diags([lower, diagonal, upper], [-1, 0, 1], format='csc')
        gauge = sp.csr_matrix(([1.0], ([0], [0])), shape=(1, size))
        matrix = sp.bmat([[tri, sp.csc_matrix(column[:, None])],
                          [gauge, sp.csc_matrix((1, 1))]], format='csc')
        with warnings.catch_warnings():
            warnings.simplefilter('error', MatrixRankWarning)
            return spsolve(matrix, rhs)
    try:
        yz = _tridiagonal(lower, diagonal, upper,
                          np.column_stack((rhs[:-1], column)))
        y, z = yz[:, 0], yz[:, 1]
        if abs(z[0]) < 1e-14:
            raise np.linalg.LinAlgError('singular amplitude constraint')
        dc = (y[0] - rhs[-1]) / z[0]
        du = y - z * dc
        check = diagonal * du + column * dc
        check[1:] += lower * du[:-1]
        check[:-1] += upper * du[1:]
        error = max(np.max(np.abs(check-rhs[:-1])), abs(du[0]-rhs[-1]))
        if not np.isfinite(error) or error > 1e-7 * (1+np.max(np.abs(rhs))):
            raise np.linalg.LinAlgError('inaccurate Schur solve')
        return np.r_[du, dc]
    except np.linalg.LinAlgError:
        # 带主元的稠密后备，通常仅在接近退化点时需要。
        matrix = np.zeros((size+1, size+1))
        matrix[np.arange(size), np.arange(size)] = diagonal
        matrix[np.arange(1, size), np.arange(size-1)] = lower
        matrix[np.arange(size-1), np.arange(1, size)] = upper
        matrix[:-1, -1] = column
        matrix[-1, 0] = 1.0
        return np.linalg.solve(matrix, rhs)


class SSolver:
    """全区间 [-S,S]；振幅是截断北极处的 u(-S)，c 为未知量。"""
    def __init__(self, n, S, N, half=False):
        self.n, self.S, self.N = n, float(S), int(N)
        self.s = np.linspace(-S, 0.0 if half else S, self.N+1)
        self.h = self.s[1] - self.s[0]
        self.th = np.tanh(self.s)
        self.ch2 = np.cosh(self.s)**2

    def F(self, w):
        u, c = w[:-1], w[-1]
        h, N = self.h, self.N
        # 不剪裁 exp：剪裁会改变原方程。溢出试探由回溯拒绝。
        with np.errstate(over='ignore', invalid='ignore'):
            reaction = -np.expm1(u)  # 1-exp(u)，小振幅时也精确
            res = np.empty(N+2)
            uss = (u[2:] - 2*u[1:-1] + u[:-2])/h**2
            us = (u[2:] - u[:-2])/(2*h)
            res[1:N] = (uss - (self.n-2)*self.th[1:N]*us
                        - c*reaction[1:-1]/self.ch2[1:N])
            res[0] = 2*(u[1]-u[0])/h**2 - c*reaction[0]/self.ch2[0]
            res[N] = 2*(u[N-1]-u[N])/h**2 - c*reaction[N]/self.ch2[N]
            res[N+1] = u[0] - self.a
        return res

    def jacobian_parts(self, w):
        u, c = w[:-1], w[-1]
        h, N = self.h, self.N
        diagonal = -2/h**2 + c*np.exp(u)/self.ch2
        lower = np.full(N, 1/h**2)
        upper = np.full(N, 1/h**2)
        lower[:-1] += (self.n-2)*self.th[1:N]/(2*h)
        upper[1:] -= (self.n-2)*self.th[1:N]/(2*h)
        upper[0] = lower[-1] = 2/h**2
        column = np.expm1(u)/self.ch2
        return lower, diagonal, upper, column

    def solve_a(self, a, u0, c0, maxit=60, tol=1e-9):
        self.a = float(a)
        w = np.r_[u0, c0].astype(float)
        for _ in range(maxit):
            f = self.F(w)
            nf = np.linalg.norm(f, np.inf)
            if not np.isfinite(nf) or w[-1] <= 1e-8:
                return w, False
            if nf < tol:
                # 拒绝 c~0 的常数解支及几乎恒定的伪收敛。
                return w, bool(np.ptp(w[:-1]) > 0.05*abs(a))
            try:
                dw = _bordered_solve(*self.jacobian_parts(w), -f)
            except (np.linalg.LinAlgError, RuntimeError, Warning):
                return w, False
            if not np.all(np.isfinite(dw)):
                return w, False
            step = 1.0
            accepted = False
            while step >= 1e-8:
                trial = w + step*dw
                if trial[-1] > 1e-8:
                    nt = np.linalg.norm(self.F(trial), np.inf)
                    if np.isfinite(nt) and (nt <= (1-1e-4*step)*nf or nt < tol):
                        w, accepted = trial, True
                        break
                step *= 0.5
            if not accepted:
                return w, False
        return w, False


class S2Solver(SSolver):
    """赤道对称 k=2 支：半区间 [-S,0]；负 a 不再描述双极峰。"""
    def __init__(self, n, S, N):
        super().__init__(n, S, N, half=True)


def eigenprofile(s, n, k):
    x = -np.tanh(s)  # cos(r)
    phi = x if k == 1 else ((n+1)*x*x-1)/n
    return phi / phi[0]  # 与截断端点振幅约束完全相容


def run_branch(solver_cls, n, a_list, c0, tag, half=False, save_pickle=False,
               spacing=0.02, base_S=10.0, max_step=0.1,
               min_step=1e-5, tol=1e-9, output_dir='.', verbose=True):
    """正负两侧分别从接近零处向外走；仅返回指定振幅的成功解。

    a_list 可混合正、负、零，可任意排序；零仅作参考，不求 Newton。
    失败时步长减半；仍失败则报出该侧未完成的目标，不冒充已算完。
    """
    amplitudes = np.asarray(list(a_list), dtype=float)
    if len(amplitudes) == 0 or not np.all(np.isfinite(amplitudes)):
        raise ValueError('a_list must contain finite amplitudes')
    if n < 2 or min(spacing, base_S, max_step, min_step, tol) <= 0:
        raise ValueError('n >= 2 and positive numerical controls required')
    if np.any((np.abs(amplitudes) > 0) & (np.abs(amplitudes) < 1e-6)):
        raise ValueError('Use |a| >= 1e-6; a=0 is a reference point only.')
    k = 2 if half else 1
    critical = 2*(n+1) if half else n
    out = []
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    def solver(a):
        # 负 a 时至少保留原来的极点截断长度，不能用 a/2+10。
        S = base_S + max(a, 0.0)/2
        length = S if half else 2*S
        return solver_cls(n, S, max(40, int(math.ceil(length/spacing))))

    def record(a, sv, w):
        resid = np.linalg.norm(sv.F(w), np.inf)
        if verbose:
            print(f'[{tag}] a={a:+.6f}, c={w[-1]:.9f}, residual={resid:.2e}', flush=True)
        out.append((float(a), float(w[-1]), w[:-1].copy(), sv.s.copy()))
        # 保存已完成目标；后续某一步失败时仍保留这些数值结果。
        save_summary(sorted(out, key=lambda row: row[0]), n, k,
                     destination/f'branch_{tag}.csv')

    for sign in (1, -1):
        targets = sorted(set(float(a) for a in amplitudes if sign*a > 0), key=abs)
        if not targets:
            continue
        seed_a = sign*min(0.05, abs(targets[0]))
        sv = solver(seed_a)
        phi = eigenprofile(sv.s, n, k)
        slope = -4*(n+1)*(n-1)/(n*(n+5)) if half else 0.0
        seed_c = critical + slope*seed_a
        w, ok = sv.solve_a(seed_a, seed_a*phi, seed_c, tol=tol)
        if not ok:
            raise RuntimeError(f'Failed to initialize the {sign:+d} side at a={seed_a}.')
        previous = (seed_a, sv, w)
        older = None
        step_size = max_step
        for target in targets:
            while abs(target-previous[0]) > 1e-12:
                ap, old_sv, old_w = previous
                distance = abs(target-ap)
                trial_step = min(step_size, distance)
                while True:
                    a = ap + sign*trial_step
                    new_sv = solver(a)
                    interpolated = np.interp(new_sv.s, old_sv.s, old_w[:-1])
                    if older is not None:
                        ao, older_sv, older_w = older
                        old_interp = np.interp(new_sv.s, older_sv.s, older_w[:-1])
                        ratio = (a-ap)/(ap-ao)
                        u0 = interpolated + ratio*(interpolated-old_interp)
                        cp = old_w[-1] + ratio*(old_w[-1]-older_w[-1])
                    else:
                        u0 = interpolated*(a/ap)
                        cp = old_w[-1]
                    u0 += (a-u0[0])*eigenprofile(new_sv.s, n, k)
                    w, ok = new_sv.solve_a(a, u0, max(float(cp), 1e-4), tol=tol)
                    if ok:
                        older, previous = previous, (a, new_sv, w)
                        step_size = min(max_step, trial_step*1.5)
                        break
                    trial_step *= 0.5
                    if trial_step < min_step:
                        raise RuntimeError(
                            f'Continuation stopped near a={ap:+.8g}, target={target:+.8g}. '
                            'No failed solution was accepted. Try a finer grid or '
                            'pseudo-arclength continuation if a fold in a is present.')
            record(target, previous[1], previous[2])

    if np.any(amplitudes == 0):
        sv = solver(0)
        out.append((0.0, float(critical), np.zeros_like(sv.s), sv.s.copy()))
        if verbose:
            print(f'[{tag}] a=0: bifurcation reference c={critical}; not a Newton solve.', flush=True)
    out.sort(key=lambda row: row[0])
    if save_pickle:
        path = Path(output_dir)/f'branch_{tag}.pkl'
        with path.open('wb') as f:
            pickle.dump(out, f)
    return out


def save_summary(out, n, k, path):
    """质量使用 s 坐标体积元 sech(s)^n；k2 在半球上归一化。"""
    trap = getattr(np, 'trapezoid', None)
    if trap is None:
        trap = np.trapz
    with Path(path).open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['a', 'c', 'c_minus_bifurcation', 'u_min', 'u_max',
                         'u_equator', 'mass_ratio_truncated', 'discrete_residual', 'kind'])
        for a, c, u, s in out:
            half = k == 2
            cls = S2Solver if half else SSolver
            sv = cls(n, -float(s[0]), len(s)-1)
            sv.a = a
            residual = np.linalg.norm(sv.F(np.r_[u, c]), np.inf)
            weight = np.cosh(s)**(-n)
            mass = trap(np.exp(u)*weight, s)/trap(weight, s)
            writer.writerow([a, c, c-(2*(n+1) if half else n), np.min(u), np.max(u),
                             np.interp(0, s, u), mass, residual,
                             'reference_only' if a == 0 else 'computed'])


def verify_against_singular(n, k, a, c, u, s):
    """原来的奇异轮廓仅用作正振幅侧参考，不用于解释负分支。"""
    if a <= 0 or n <= 2:
        print('Skipping positive-pole singular-profile comparison for this amplitude/dimension.')
        return float('nan')
    r = r_of_s(s)
    if k == 1:
        ust = np.log((n-2)/(2*(n-1))) - 2*np.log(np.sin(r/2))
    else:
        ust = np.log((n-2)/(n-1)) - 2*np.log(np.sin(r))
    mask = r > 1.0
    return float(np.max(np.abs(u[mask]-ust[mask])))


def plot_branch(out, n, k, output_dir='.', show=True):
    try:
        import matplotlib
        if not show:
            matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('matplotlib is not installed; CSV output is available. Install it to plot.')
        return
    critical = 2*(n+1) if k == 2 else n
    cstar = k*(n-1)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for sign, color, label in [(-1, 'tab:orange', 'a < 0'), (1, 'tab:blue', 'a > 0')]:
        rows = [row for row in out if sign*row[0] > 0]
        if not rows:
            continue
        aa = np.array([row[0] for row in rows])
        cc = np.array([row[1] for row in rows])
        ax.plot(aa, cc, 'o-', ms=3, color=color, label=label)
    ax.plot(0, critical, 'k*', ms=10, label='linear bifurcation')
    ax.axhline(critical, color='gray', ls=':', lw=1)
    ax.axhline(cstar, color='red', ls='--', lw=1, label='positive-side reference')
    ax.set(xlabel='a = u(0)', ylabel='λ', title=f'λ-a graph on S^{n}')
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    destination = Path(output_dir)/f'bifurcation_n{n}_k{k}_signed.png'
    fig.savefig(destination, dpi=160)
    print(f'Figure saved: {destination}')
    if show:
        plt.show()
    plt.close(fig)


def main():
    # ===== 直接在这里修改配置；正数、负数可混合，顺序任意 =====
    mode = 'k2'
    n = 10                 # S^n，论文记号 N=n+1
    a_list = np.r_[np.arange(-20.0, -0.049, 0.05),
                   0.0, np.arange(0.05, 10.001, 0.05)].tolist()
    # 更长负分支示例：a_list = [-0.1, -0.5, -1, -2, -3]
    # 原正分支仍可使用：a_list = np.arange(0.0001, 13, 0.1).tolist()
    # =======================================================
    argv = sys.argv[1:]
    # 保持原命令行格式，负 CSV 不会被 argparse 误读为选项。
    if argv and argv[0] in ('k1', 'k2'):
        if len(argv) < 3:
            raise SystemExit('Usage: script.py k2 10 "-1,-0.1,0.1,1" [options]')
        mode, n = argv[0], int(argv[1])
        a_list = [float(x.strip()) for x in argv[2].split(',') if x.strip()]
        argv = argv[3:]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spacing', type=float, default=0.02)
    parser.add_argument('--base-S', type=float, default=10.0)
    parser.add_argument('--max-step', type=float, default=0.1)
    parser.add_argument('--no-show', action='store_true')
    parser.add_argument('--save-pickle', action='store_true')
    parser.add_argument('--output-dir', default=str(Path(__file__).resolve().parent))
    args = parser.parse_args(argv)
    destination = Path(args.output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    half = mode == 'k2'
    k = 2 if half else 1
    cls = S2Solver if half else SSolver
    critical = 2*(n+1) if half else n
    tag = f'n{n}k{k}_signed'
    out = run_branch(cls, n, a_list, critical, tag, half=half,
                     spacing=args.spacing, base_S=args.base_S, max_step=args.max_step,
                     save_pickle=args.save_pickle, output_dir=destination)
    csv_path = destination/f'branch_{tag}.csv'
    save_summary(out, n, k, csv_path)
    print(f'CSV saved: {csv_path}')
    plot_branch(out, n, k, destination, show=not args.no_show)


if __name__ == '__main__':
    main()
