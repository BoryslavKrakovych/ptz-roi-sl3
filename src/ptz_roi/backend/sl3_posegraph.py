"""
sl3_posegraph.py
================
Ядро бекенду PTZ-ROI.

Реалізує:
  * Алгебру/групу SL(3): hat/vee, Exp/Log, нормування гомографії до det=1.
  * Оптимізацію ГРАФА ПОЗ на многовиді SL(3) методом Гаусса–Ньютона
    з числовими якобіанами (стартовий варіант за планом; аналітичні — згодом).

Модель:
  Поза кадру i:  H_i ∈ SL(3)  — гомографія (світова площина -> кадр i).
  Опорний кадр 0 зафіксовано: H_0 = I (калібрування калібрувальної свободи).
  Ребро (i, j) з виміром Z_ij (гомографія кадр_i -> кадр_j):
      прогноз  P_ij = H_j · H_i^{-1}
      нев'язка e_ij = Log( Z_ij^{-1} · P_ij ) ∈ R^8
  Ціль:  minimize  Σ_(i,j)  e_ij^T · Ω_ij · e_ij    (Ω — інформаційна матриця)

Призначення: усунути накопичувальний дрейф ланцюгової одометрії за рахунок
глобальної оптимізації всіх поз з урахуванням ребер-циклів (loop closure).
"""

import numpy as np
from scipy.linalg import expm, logm

# ---------------------------------------------------------------------------
# Базис алгебри sl(3) (8 безслідних генераторів).
# Узгоджений з vee()/hat() нижче.
# ---------------------------------------------------------------------------
# G1: tx, G2: ty, G3: верхній зсув, G4: нижній зсув,
# G5: масштаб x проти y, G6: змішаний масштаб, G7: px, G8: py
_G = np.zeros((8, 3, 3), dtype=np.float64)
_G[0, 0, 2] = 1.0
_G[1, 1, 2] = 1.0
_G[2, 0, 1] = 1.0
_G[3, 1, 0] = 1.0
_G[4, 0, 0] = 1.0; _G[4, 1, 1] = -1.0
_G[5, 1, 1] = 1.0; _G[5, 2, 2] = -1.0
_G[6, 2, 0] = 1.0
_G[7, 2, 1] = 1.0


def hat(xi):
    """R^8 -> sl(3) (безслідна 3x3 матриця) у заданому базисі."""
    xi = np.asarray(xi, dtype=np.float64).reshape(8)
    return np.tensordot(xi, _G, axes=(0, 0))


def vee(M):
    """sl(3) -> R^8 (обернена до hat)."""
    M = np.asarray(M, dtype=np.float64)
    xi = np.empty(8, dtype=np.float64)
    xi[0] = M[0, 2]
    xi[1] = M[1, 2]
    xi[2] = M[0, 1]
    xi[3] = M[1, 0]
    xi[4] = M[0, 0]
    xi[5] = M[0, 0] + M[1, 1]
    xi[6] = M[2, 0]
    xi[7] = M[2, 1]
    return xi


# Матрична форма vee для векторизації: vee(M) = _VEE_MAT @ M.flatten()
# flat-індекс елемента M[i,j] = 3*i + j
_VEE_MAT = np.zeros((8, 9), dtype=np.float64)
_VEE_MAT[0, 3*0 + 2] = 1.0
_VEE_MAT[1, 3*1 + 2] = 1.0
_VEE_MAT[2, 3*0 + 1] = 1.0
_VEE_MAT[3, 3*1 + 0] = 1.0
_VEE_MAT[4, 3*0 + 0] = 1.0
_VEE_MAT[5, 3*0 + 0] = 1.0; _VEE_MAT[5, 3*1 + 1] = 1.0
_VEE_MAT[6, 3*2 + 0] = 1.0
_VEE_MAT[7, 3*2 + 1] = 1.0


def normalize_sl3(H):
    """Нормує довільну невироджену 3x3 до det=1 (представник SL(3))."""
    H = np.asarray(H, dtype=np.float64)
    d = np.linalg.det(H)
    if abs(d) < 1e-300:
        raise ValueError("singular homography in normalize_sl3")
    return H / np.sign(d) / (abs(d) ** (1.0 / 3.0))


def sl3_exp(xi):
    """Exp: R^8 -> SL(3)."""
    return expm(hat(xi))


def sl3_log(H):
    """
    Log: SL(3) -> R^8. Швидкий ряд log(I+A)=A-A²/2+A³/3-... для малих ‖H-I‖
    (типово під час оптимізації, ×30 швидше за logm), із точним fallback на logm
    для великих обертань/масштабів.
    """
    H = normalize_sl3(H)
    A = H - np.eye(3)
    if np.linalg.norm(A) > 0.4:
        M = np.real(logm(H))
    else:
        M = np.zeros((3, 3)); Ak = np.eye(3); s = 1.0
        for k in range(1, 9):                 # 8 членів ряду достатньо для ‖A‖<0.4
            Ak = Ak @ A
            M = M + s * Ak / k
            s = -s
    M = M - np.trace(M) / 3.0 * np.eye(3)      # прибрати слід (лишитись у sl(3))
    return _VEE_MAT @ M.reshape(9)


# ---------------------------------------------------------------------------
# Адʼюнкти та обернений лівий якобіан (для АНАЛІТИЧНИХ якобіанів графа поз)
# ---------------------------------------------------------------------------
def ad_algebra(xi):
    """Матриця 8x8 алгебраїчного адʼюнкта ad_xi: eta -> [hat(xi), hat(eta)]."""
    X = hat(xi)
    # XG[k] = X·G_k - G_k·X для всіх k одночасно (8,3,3)
    XG = np.einsum('ij,kjl->kil', X, _G) - np.einsum('kij,jl->kil', _G, X)
    return _VEE_MAT @ XG.reshape(8, 9).T   # (8,8): стовпець k = vee(XG[k])


def Ad_group(H):
    """Матриця 8x8 групового адʼюнкта Ad_H: xi -> vee(H · hat(xi) · H^{-1})."""
    Hi = np.linalg.inv(H)
    # HGHi[k] = H·G_k·Hi для всіх k одночасно
    HGHi = np.einsum('ij,kjl,lm->kim', H, _G, Hi)
    return _VEE_MAT @ HGHi.reshape(8, 9).T


# Числа Бернуллі B_0..B_10 (B_1 = -1/2) для ряду оберненого лівого якобіана.
_BERNOULLI = np.array([
    1.0, -0.5, 1.0/6.0, 0.0, -1.0/30.0, 0.0,
    1.0/42.0, 0.0, -1.0/30.0, 0.0, 5.0/66.0
], dtype=np.float64)
_FACT = np.array([1.0, 1.0, 2.0, 6.0, 24.0, 120.0,
                  720.0, 5040.0, 40320.0, 362880.0, 3628800.0], dtype=np.float64)


def left_jac_inv(e, terms=11):
    """
    Обернений ЛІВИЙ якобіан SL(3) у точці e ∈ R^8:
        J_l^{-1}(e) = Σ_{n>=0} (B_n / n!) (ad_e)^n
    Тотожність: Log(Exp(ε)·Exp(e)) ≈ e + J_l^{-1}(e)·ε.
    """
    a = ad_algebra(e)
    J = np.eye(8, dtype=np.float64)
    ak = np.eye(8, dtype=np.float64)
    for n in range(1, min(terms, len(_BERNOULLI))):
        ak = ak @ a
        bn = _BERNOULLI[n]
        if bn != 0.0:
            J += (bn / _FACT[n]) * ak
    return J


# --- пакетні версії (ті самі формули для багатьох ребер одразу) ---
def _normalize_sl3_batch(H):
    d = np.linalg.det(H)
    return H / (np.sign(d) * np.abs(d) ** (1.0 / 3.0))[:, None, None]


def _logm_eig_batch(H):
    """Головний логарифм через власні числа (той самий, що logm, для
    діагоналізовних матриць); погано обумовлені випадки — через logm."""
    w, V = np.linalg.eig(H)
    out = np.empty(H.shape)
    cond = np.linalg.cond(V)
    ok = np.isfinite(cond) & (cond < 1e6) & np.all(np.abs(w) > 1e-12, axis=1)
    if np.any(ok):
        L = V[ok] @ (np.log(w[ok].astype(complex))[:, :, None] * np.linalg.inv(V[ok]))
        out[ok] = np.real(L)
    for n in np.nonzero(~ok)[0]:
        out[n] = np.real(logm(H[n]))
    return out


def sl3_log_batch(H):
    """sl3_log для стосу (N,3,3) -> (N,8)."""
    H = _normalize_sl3_batch(H)
    A = H - np.eye(3)
    big = np.linalg.norm(A, axis=(1, 2)) > 0.4
    M = np.zeros_like(H)
    Ak = np.broadcast_to(np.eye(3), H.shape).copy()
    sgn = 1.0
    for k in range(1, 9):
        Ak = Ak @ A
        M += sgn * Ak / k
        sgn = -sgn
    idx = np.nonzero(big)[0]
    if len(idx):
        M[idx] = _logm_eig_batch(H[idx])
    M = M - (np.trace(M, axis1=1, axis2=2) / 3.0)[:, None, None] * np.eye(3)
    return M.reshape(-1, 9) @ _VEE_MAT.T


def ad_algebra_batch(xi):
    X = np.tensordot(xi, _G, axes=(1, 0))                       # (N,3,3)
    XG = np.einsum('nij,kjl->nkil', X, _G) - np.einsum('kij,njl->nkil', _G, X)
    return np.einsum('pq,nkq->npk', _VEE_MAT, XG.reshape(len(xi), 8, 9))


def left_jac_inv_batch(e, terms=11):
    a = ad_algebra_batch(e)
    J = np.broadcast_to(np.eye(8), a.shape).copy()
    ak = J.copy()
    for n in range(1, min(terms, len(_BERNOULLI))):
        ak = ak @ a
        bn = _BERNOULLI[n]
        if bn != 0.0:
            J += (bn / _FACT[n]) * ak
    return J


def Ad_group_batch(H):
    Hi = np.linalg.inv(H)
    HGHi = np.einsum('nij,kjl,nlm->nkim', H, _G, Hi)
    return np.einsum('pq,nkq->npk', _VEE_MAT, HGHi.reshape(len(H), 8, 9))


# ---------------------------------------------------------------------------
# Граф поз
# ---------------------------------------------------------------------------
class Edge:
    """Ребро-вимір між позами i та j: Z = гомографія (кадр_i -> кадр_j)."""
    __slots__ = ("i", "j", "Z", "Omega", "is_loop")

    def __init__(self, i, j, Z, omega=None, is_loop=False):
        self.i = int(i)
        self.j = int(j)
        self.Z = normalize_sl3(Z)
        self.Omega = np.eye(8) if omega is None else np.asarray(omega, dtype=np.float64)
        self.is_loop = bool(is_loop)


class PoseGraphSL3:
    """
    Граф поз на SL(3). Пози — список 3x3 матриць (поза 0 зафіксована).
    Оптимізація — Гаусс–Ньютон з лівим збуренням H_i <- Exp(dξ_i)·H_i
    та числовими якобіанами нев'язок.
    """

    def __init__(self, use_analytic=True):
        self.poses = []     # list[np.ndarray 3x3], SL(3)
        self.edges = []     # list[Edge]
        self.fixed = {0}    # індекси зафіксованих поз
        self.use_analytic = use_analytic   # аналітичні якобіани (швидко) vs числові

    # --- побудова ---
    def add_pose(self, H):
        self.poses.append(normalize_sl3(H))
        return len(self.poses) - 1

    def add_edge(self, i, j, Z, omega=None, is_loop=False):
        self.edges.append(Edge(i, j, Z, omega, is_loop))

    # --- нев'язка одного ребра ---
    def _residual(self, edge, poses=None):
        P = self.poses if poses is None else poses
        Hi = P[edge.i]
        Hj = P[edge.j]
        Pij = Hj @ np.linalg.inv(Hi)            # прогноз кадр_i -> кадр_j
        err = sl3_log(np.linalg.inv(edge.Z) @ Pij)
        return err

    @staticmethod
    def _robust_weight(r, omega, delta):
        """
        Вага робастного ядра Коші для зваженого квадрата нев'язки s = r^T Ω r.
        Послаблює вплив хибних ребер (помилкові цикли). delta<=0 -> без робастності.
        """
        if delta <= 0:
            return 1.0
        s = float(r @ omega @ r)
        return 1.0 / (1.0 + s / (delta * delta))

    def total_error(self, robust_delta=0.0, edges=None):
        edges = self.edges if edges is None else edges
        if not edges:
            return 0.0
        r, _, _, Om = self._linearize_batch(edges, jacobians=False)
        q = np.einsum('ni,nij,nj->n', r, Om, r)
        if robust_delta > 0:
            q = q / (1.0 + q / (robust_delta * robust_delta))
        return float(q.sum())

    def _linearize_batch(self, edges, jacobians=True):
        """Нев'язки (і аналітичні якобіани) всіх ребер одразу — ті самі формули,
        що _residual / _edge_jacobians_analytic."""
        Hi = np.stack([self.poses[e.i] for e in edges])
        Hj = np.stack([self.poses[e.j] for e in edges])
        Zinv = np.linalg.inv(np.stack([e.Z for e in edges]))
        Om = np.stack([e.Omega for e in edges])
        E = _normalize_sl3_batch(Zinv @ Hj @ np.linalg.inv(Hi))
        r = sl3_log_batch(E)
        if not jacobians:
            return r, None, None, Om
        Jli = left_jac_inv_batch(r)
        Ji = -Jli @ Ad_group_batch(E)
        Jj = Jli @ Ad_group_batch(Zinv)
        return r, Ji, Jj, Om

    # --- АНАЛІТИЧНІ якобіани нев'язки ребра ---
    # Похідні (ліве збурення H <- Exp(δ)·H):
    #   E = Z^{-1}·H_j·H_i^{-1},  e = Log(E)
    #   ∂e/∂δ_i = - J_l^{-1}(e) · Ad_E
    #   ∂e/∂δ_j = + J_l^{-1}(e) · Ad_{Z^{-1}}
    def _edge_jacobians_analytic(self, edge):
        Hi = self.poses[edge.i]
        Hj = self.poses[edge.j]
        Zinv = np.linalg.inv(edge.Z)
        E = normalize_sl3(Zinv @ Hj @ np.linalg.inv(Hi))
        e = sl3_log(E)
        Jli = left_jac_inv(e)
        Ji = -Jli @ Ad_group(E)
        Jj = Jli @ Ad_group(Zinv)
        return e, Ji, Jj

    # --- числові якобіани (резерв / валідація) ---
    def _edge_jacobians_numeric(self, edge, eps=1e-6):
        r0 = self._residual(edge)
        Ji = np.zeros((8, 8))
        Jj = np.zeros((8, 8))
        base_i = self.poses[edge.i]
        base_j = self.poses[edge.j]
        for k in range(8):
            d = np.zeros(8); d[k] = eps
            self.poses[edge.i] = sl3_exp(d) @ base_i
            ri = self._residual(edge)
            self.poses[edge.i] = base_i
            Ji[:, k] = (ri - r0) / eps
            self.poses[edge.j] = sl3_exp(d) @ base_j
            rj = self._residual(edge)
            self.poses[edge.j] = base_j
            Jj[:, k] = (rj - r0) / eps
        return r0, Ji, Jj

    def _edge_jacobians(self, edge, eps=1e-6):
        if self.use_analytic:
            return self._edge_jacobians_analytic(edge)
        return self._edge_jacobians_numeric(edge, eps)

    # --- один крок Гаусса–Ньютона ---
    def _gn_step(self, lm_lambda=0.0, robust_delta=0.0, active=None, edges=None):
        # active: список вільних поз (решта зафіксовані); edges: ребра, що торкаються active.
        # Тоді система складається лише для вільних поз — те саме рішення, що й з
        # фіксацією в повній системі, але без розрахунку незмінної частини графа.
        if active is None:
            active = list(range(len(self.poses)))
            col = {i: i for i in active}
            edges = self.edges
            fixed = self.fixed
        else:
            col = {p: k for k, p in enumerate(active)}
            fixed = ()
        n = len(active)
        H = np.zeros((8 * n, 8 * n))
        b = np.zeros(8 * n)
        if self.use_analytic and edges:
            R, JI, JJ, OM = self._linearize_batch(edges)
            if robust_delta > 0:
                q = np.einsum('ni,nij,nj->n', R, OM, R)
                OM = OM * (1.0 / (1.0 + q / (robust_delta * robust_delta)))[:, None, None]
            lin = zip(R, JI, JJ, OM)
        else:
            lin = None
        for k, e in enumerate(edges):
            if lin is not None:
                r, Ji, Jj, Om = next(lin)
            else:
                r, Ji, Jj = self._edge_jacobians(e)
                w = self._robust_weight(r, e.Omega, robust_delta) if robust_delta > 0 else 1.0
                Om = w * e.Omega
            ci, cj = col.get(e.i), col.get(e.j)
            if ci is not None:
                si = 8 * ci
                H[si:si+8, si:si+8] += Ji.T @ Om @ Ji
                b[si:si+8] += Ji.T @ Om @ r
            if cj is not None:
                sj = 8 * cj
                H[sj:sj+8, sj:sj+8] += Jj.T @ Om @ Jj
                b[sj:sj+8] += Jj.T @ Om @ r
            if ci is not None and cj is not None:
                Hij = Ji.T @ Om @ Jj
                H[si:si+8, sj:sj+8] += Hij
                H[sj:sj+8, si:si+8] += Hij.T
        # фіксація поз (gauge): занулити їхні блоки, поставити одиницю на діагональ
        for f in fixed:
            sf = 8 * f
            H[sf:sf+8, :] = 0.0
            H[:, sf:sf+8] = 0.0
            H[sf:sf+8, sf:sf+8] = np.eye(8)
            b[sf:sf+8] = 0.0
        # Левенберг–Марквардт демпфування
        if lm_lambda > 0.0:
            H = H + lm_lambda * np.diag(np.diag(H))
        # розв'язок H·dx = -b. Для невеликих графів ЩІЛЬНИЙ розв'язувач швидший
        # (накладні csr_matrix не окупаються); для великих — розріджений.
        try:
            if n * 8 <= 800:                      # ~100 поз і менше -> щільний
                dx = np.linalg.solve(H, -b)
            else:
                from scipy.sparse import csr_matrix
                from scipy.sparse.linalg import spsolve
                dx = spsolve(csr_matrix(H), -b)
            if not np.all(np.isfinite(dx)):
                raise ValueError("non-finite solution")
        except Exception:
            try:
                dx = np.linalg.solve(H, -b)
            except np.linalg.LinAlgError:
                dx = np.linalg.lstsq(H, -b, rcond=None)[0]
        # застосувати оновлення (ліве збурення)
        for p, k in col.items():
            if p in fixed:
                continue
            d = dx[8*k:8*k+8]
            self.poses[p] = sl3_exp(d) @ self.poses[p]
        return float(np.linalg.norm(dx))

    def optimize(self, iters=30, tol=1e-9, lm_lambda=1e-3, robust_delta=0.0, verbose=False,
                 active=None, edges=None):
        """Оптимізує граф. robust_delta>0 вмикає робастне ядро Коші (стійкість до
        хибних ребер-циклів). Повертає історію похибок.
        active/edges — лише ці пози вільні й лише ці ребра їх торкаються (див. optimize_local);
        похибка тоді рахується за цими ребрами: решта від вільних поз не залежить."""
        err_before = self.total_error(robust_delta, edges)
        hist = [err_before]
        lam = lm_lambda
        for it in range(iters):
            snapshot = [P.copy() for P in self.poses]
            step = self._gn_step(lm_lambda=lam, robust_delta=robust_delta, active=active, edges=edges)
            err_after = self.total_error(robust_delta, edges)   # єдиний виклик за ітерацію
            # простий LM-контроль: якщо погіршили — відкат і збільшення демпфування
            if err_after > err_before:
                self.poses = snapshot
                lam *= 5.0
                # err_before лишається тим самим (відкат)
            else:
                lam = max(lam / 3.0, 1e-9)
                err_before = err_after
            hist.append(err_before)
            if verbose:
                print(f"  iter {it:02d}: error={hist[-1]:.6e}  |dx|={step:.3e}  lambda={lam:.1e}")
            if step < tol:
                break
        return hist

    def optimize_robust(self, plain_iters=60, robust_schedule=(5.0, 3.0),
                        robust_iters=20, lm_lambda=1e-2, tol=1e-10,
                        max_seconds=120.0, verbose=False):
        """
        Двофазна оптимізація: спершу ПЛОСКА (добра ініціалізація), потім ГРАДУЙОВАНЕ
        робастне ядро Коші зі спадним delta. Зберігає НАЙКРАЩЕ рішення за ПЛОСКОЮ
        похибкою (робастне переважування може «покращувати» зважену ціль, погіршуючи
        реальну) і має бюджет часу max_seconds.
        """
        import time
        t0 = time.time()
        hist = self.optimize(iters=plain_iters, tol=tol, lm_lambda=lm_lambda, verbose=verbose)
        best_err = self.total_error(0.0)            # ПЛОСКА похибка
        best_poses = [P.copy() for P in self.poses]
        for dl in robust_schedule:
            if time.time() - t0 > max_seconds:
                break
            hist += self.optimize(iters=robust_iters, tol=tol, lm_lambda=lm_lambda,
                                   robust_delta=dl, verbose=verbose)
            e = self.total_error(0.0)
            if e < best_err:
                best_err = e
                best_poses = [P.copy() for P in self.poses]
        # відкат до найкращого за плоскою похибкою
        self.poses = best_poses
        return hist

    def optimize_local(self, window, iters=15, lm_lambda=1e-2, tol=1e-11,
                       robust_delta=0.0, verbose=False):
        """
        Локальний bundle adjustment: оптимізує ЛИШЕ пози у вікні `window`
        (множина індексів), а решту тимчасово фіксує. Швидко й інкрементально —
        для уточнення останніх N keyframes без перерахунку всієї карти.
        Ребра враховуються всі (зв'язок вікна з рештою через фіксовані сусіди).
        """
        # Вільні — пози вікна (крім вихідно зафіксованих); решта зафіксована.
        # Система складається лише для вільних поз і ребер, що їх торкаються.
        active = sorted(int(i) for i in window if int(i) not in self.fixed)
        if not active:
            return []
        aset = set(active)
        edges = [e for e in self.edges if e.i in aset or e.j in aset]
        return self.optimize(iters=iters, tol=tol, lm_lambda=lm_lambda,
                             robust_delta=robust_delta, verbose=verbose,
                             active=active, edges=edges)

    def add_pose_with_local_ba(self, *args, **kwargs):
        """Заглушка-нагадування: інкрементальний режим викликає optimize_local
        після кожного нового keyframe (див. frontend)."""
        raise NotImplementedError
