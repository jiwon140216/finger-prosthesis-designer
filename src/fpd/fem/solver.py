"""선형 탄성 정적 해석 (scikit-fem, 2차 사면체 P2).

    ∫ σ(u) : ε(v) dV = ∫ t · v dA          σ = λ tr(ε) I + 2μ ε,   ε = (∇u + ∇uᵀ)/2
    λ = Eν / ((1+ν)(1−2ν)),   μ = E / (2(1+ν))

경계조건
    고정: 지정한 경계면의 모든 자유도 = 0 (핀 구멍을 핀이 잡아 준다고 보는 단순화 → 구멍 가장자리 응력이 약간 과대)
    균일 하중: 면적으로 나눈 일정한 표면력
    압력: 면마다 정해 준 압력 (손가락 접촉)
    지압(핀 하중): 구멍 면에 cos 분포 압력 p = p0·max(0, −n·e) (핀이 미는 쪽 반원만). 합력이 정확히 F 가 되게 p0 를 맞춘다.

응력은 각 요소 꼭짓점에서 계산(P2 의 기울기는 요소 안에서 1차)하고, 표시용으로는 절점 평균을 쓴다.
보고하는 최댓값은 요소 꼭짓점 값의 최댓값(평균 전)이다.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .mesh import TetMesh


def lame(E: float, nu: float) -> tuple[float, float]:
    return E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))


@dataclass
class SurfaceLoad:
    facets: np.ndarray  # 경계 면 번호
    force: np.ndarray  # (3,) 합력 [N]
    kind: str = "uniform"  # "uniform" | "bearing" | "pressure"
    center: tuple[float, float] = (0.0, 0.0)  # bearing: 구멍 축 (z 방향) 위치
    name: str = ""
    pressure: np.ndarray | None = None  # pressure: 면마다의 압력 [MPa] (force 는 그 합력)


@dataclass
class FEMResult:
    points: np.ndarray  # (N, 3)
    tets: np.ndarray  # (M, 4)
    displacement: np.ndarray  # (N, 3) mm
    von_mises: np.ndarray  # (N,) 절점 평균 MPa
    von_mises_elem_max: np.ndarray  # (M,) 요소 꼭짓점 최댓값
    max_principal: np.ndarray  # (N,) 절점 평균 최대 주응력
    applied_force: np.ndarray  # (3,)
    reaction_force: np.ndarray  # (3,)
    n_dofs: int
    solve_seconds: float
    solver: str
    load_magnitude: float = 0.0  # 각 하중 합력 크기의 합 [N]
    free_body: bool = False
    load_imbalance: float = 0.0  # 관성 경감으로 상쇄한 불평형: max(합력/하중 크기, 합모멘트/(하중 크기×부품 길이))
    notes: list[str] = field(default_factory=list)

    @property
    def residual_reaction_ratio(self) -> float:
        """3-2-1 구속 반력 / 하중 크기. 하중이 스스로 평형이면 0 에 가까워야 한다."""
        return float(np.linalg.norm(self.reaction_force) / max(self.load_magnitude, 1e-30))

    @property
    def max_von_mises(self) -> float:
        return float(self.von_mises_elem_max.max())

    @property
    def max_von_mises_point(self) -> np.ndarray:
        e = int(np.argmax(self.von_mises_elem_max))
        return self.points[self.tets[e]].mean(axis=0)

    @property
    def max_displacement(self) -> float:
        return float(np.linalg.norm(self.displacement, axis=1).max())

    @property
    def equilibrium_error(self) -> float:
        """|반력 + 하중| / |하중|  (0 이면 평형)."""
        a = np.linalg.norm(self.applied_force)
        return float(np.linalg.norm(self.reaction_force + self.applied_force) / max(a, 1e-30))

    def percentile_von_mises(self, q: float) -> float:
        return float(np.percentile(self.von_mises_elem_max, q))


class LinearElasticModel:
    def __init__(self, mesh: TetMesh, youngs_modulus: float, poisson: float):
        from skfem import Basis, ElementTetP2, ElementVector, MeshTet

        self.tetmesh = mesh
        self.E, self.nu = float(youngs_modulus), float(poisson)
        self.mesh = MeshTet(np.ascontiguousarray(mesh.points.T), np.ascontiguousarray(mesh.tets.T))
        self.element = ElementVector(ElementTetP2())
        self.basis = Basis(self.mesh, self.element, intorder=2)
        self._K = None
        self._M = None
        self._pmg: tuple | None = None  # (I, 전처리기): 같은 구속이면 하중만 바꿔 다시 쓴다

    # --- 경계 선택 -------------------------------------------------------
    def boundary_facets(self, predicate) -> np.ndarray:
        """predicate(x) → bool. x 는 (3, n) 면 중점 좌표."""
        return self.mesh.facets_satisfying(predicate, boundaries_only=True)

    def facet_area(self, facets: np.ndarray) -> float:
        from skfem import FacetBasis, Functional

        fb = FacetBasis(self.mesh, self.element, facets=facets)

        @Functional
        def one(w):
            return 1.0 + 0.0 * w.x[0]

        return float(one.assemble(fb))

    # --- 조립 · 풀이 -------------------------------------------------------
    def stiffness(self):
        if self._K is None:
            from skfem import asm
            from skfem.models.elasticity import linear_elasticity

            self._K = asm(linear_elasticity(*lame(self.E, self.nu)), self.basis)
        return self._K

    def _component_sum(self, vec: np.ndarray) -> np.ndarray:
        return np.array([vec[idx].sum() for idx in self.basis.split_indices()])

    def load_vector(self, loads: list[SurfaceLoad]) -> tuple[np.ndarray, np.ndarray]:
        from skfem import FacetBasis, LinearForm

        f_total = np.zeros(self.basis.N)
        applied = np.zeros(3)
        for ld in loads:
            if len(ld.facets) == 0:
                raise ValueError(f"하중 '{ld.name}' 을 걸 면을 찾지 못했습니다")
            fb = FacetBasis(self.mesh, self.element, facets=ld.facets)
            F = np.asarray(ld.force, dtype=float)
            if ld.kind == "uniform":
                area = self.facet_area(ld.facets)
                t = F / area

                @LinearForm
                def form(v, w, t=t):
                    return t[0] * v[0] + t[1] * v[1] + t[2] * v[2]

                vec = form.assemble(fb)
            elif ld.kind == "bearing":
                e = F / np.linalg.norm(F)
                cx, cy = ld.center

                @LinearForm
                def form(v, w, e=e):
                    n = w.n
                    p = np.maximum(0.0, -(n[0] * e[0] + n[1] * e[1] + n[2] * e[2]))
                    return -p * (n[0] * v[0] + n[1] * v[1] + n[2] * v[2])

                vec = form.assemble(fb)
                tot = self._component_sum(vec)
                along = float(tot @ e)
                if along <= 0:
                    raise ValueError(f"지압 하중 '{ld.name}': 하중 방향에 닿는 구멍 면이 없습니다")
                vec *= np.linalg.norm(F) / along
            elif ld.kind == "pressure":
                p_facet = np.asarray(ld.pressure, dtype=float)[:, None]  # (면, 적분점) 으로 퍼진다

                @LinearForm
                def form(v, w, p=p_facet):
                    n = w.n
                    return -p * (n[0] * v[0] + n[1] * v[1] + n[2] * v[2])

                vec = form.assemble(fb)
            else:
                raise ValueError(ld.kind)
            f_total += vec
            applied += self._component_sum(vec)
        return f_total, applied

    def load_moment(self, vec: np.ndarray, about=(0.0, 0.0, 0.0)) -> np.ndarray:
        """하중 벡터의 합모멘트 Σ (x − about) × f  [N·mm]."""
        idx = self.basis.split_indices()
        X = [self.basis.doflocs[:, i] - np.asarray(about, dtype=float)[:, None] for i in idx]
        fx, fy, fz = (vec[i] for i in idx)
        return np.array([
            (X[2][1] * fz).sum() - (X[1][2] * fy).sum(),
            (X[0][2] * fx).sum() - (X[2][0] * fz).sum(),
            (X[1][0] * fy).sum() - (X[0][1] * fx).sum(),
        ])

    def rigid_modes(self) -> np.ndarray:
        """자유도 공간의 강체 운동 6개 (병진 x, y, z, 회전 x, y, z), (Ndof, 6)."""
        idx = self.basis.split_indices()
        Phi = np.zeros((self.basis.N, 6))
        for k in range(3):
            Phi[idx[k], k] = 1.0
        X = [self.basis.doflocs[:, i] for i in idx]
        Phi[idx[1], 3], Phi[idx[2], 3] = -X[1][2], X[2][1]  # 회전 x: (0, −z, y)
        Phi[idx[0], 4], Phi[idx[2], 4] = X[0][2], -X[2][0]  # 회전 y: (z, 0, −x)
        Phi[idx[0], 5], Phi[idx[1], 5] = -X[0][1], X[1][0]  # 회전 z: (−y, x, 0)
        return Phi

    def _load_size(self, ld: SurfaceLoad) -> float:
        """하중 크기 [N]. 압력은 서로 상쇄될 수 있어 합력 대신 ∫p dA 를 쓴다."""
        if ld.kind != "pressure":
            return float(np.linalg.norm(ld.force))
        p = self.mesh.p[:, self.mesh.facets[:, ld.facets]]
        area = 0.5 * np.linalg.norm(np.cross((p[:, 1] - p[:, 0]).T, (p[:, 2] - p[:, 0]).T), axis=1)
        return float(np.abs(ld.pressure) @ area)

    def _inertia_relief(self, f: np.ndarray, loads) -> tuple[np.ndarray, float]:
        """하중의 남은 합력·합모멘트를 강체 가속도에 해당하는 체적력으로 상쇄한다 (관성 경감).

        이산화 오차로 남은 아주 작은 불평형이 3-2-1 구속점에 집중력으로 걸려 가짜 응력 집중을
        만들지 않게 한다. 보정량(불평형 / 하중 크기)을 결과에 남기며, 크면 하중 설정이 틀린 것이다.
        """
        if self._M is None:
            from skfem import BilinearForm

            @BilinearForm
            def mass(u, v, w):
                return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]

            self._M = mass.assemble(self.basis)
        Phi = self.rigid_modes()
        MPhi = self._M @ Phi
        r = Phi.T @ f
        c = np.linalg.solve(Phi.T @ MPhi, r)
        f2 = f - MPhi @ c
        mag = sum(self._load_size(ld) for ld in loads)
        # 힘 불평형 / 하중 크기,  모멘트 불평형 / (하중 크기 × 부품 대표 길이). 둘 중 큰 값
        p = self.mesh.p
        length = float(np.linalg.norm(p.max(axis=1) - p.min(axis=1)))
        imb_f = float(np.linalg.norm(r[:3]) / max(mag, 1e-30))
        imb_m = float(np.linalg.norm(r[3:]) / max(mag * length, 1e-30))
        imbalance = max(imb_f, imb_m)
        if imbalance > 0.05:
            raise RuntimeError(
                f"하중이 평형이 아닙니다 (힘 불평형 {imb_f:.1%}, 모멘트 불평형 {imb_m:.1%}). 하중 설정을 확인하세요."
            )
        return f2, imbalance

    def _remove_rigid_motion(self, u: np.ndarray) -> np.ndarray:
        """자유물체의 변위는 강체 운동만큼 정해지지 않고 3-2-1 구속점 위치에 따라 달라진다.
        질량 가중 평균 이동·회전을 빼서 메쉬 번호와 무관한 '변형' 변위로 만든다 (응력은 그대로)."""
        Phi = self.rigid_modes()
        MPhi = self._M @ Phi
        return u - Phi @ np.linalg.solve(Phi.T @ MPhi, MPhi.T @ u)

    def _three_two_one(self) -> np.ndarray:
        """강체 운동만 막는 최소 구속 (3-2-1). 하중이 스스로 평형이면 반력은 0 에 가깝다."""
        p = self.mesh.p
        a = int(np.argmin(p[0]))
        b = int(np.argmax(np.linalg.norm(p - p[:, [a]], axis=0)))
        ab = p[:, b] - p[:, a]
        d = np.linalg.norm(np.cross((p - p[:, [a]]).T, ab), axis=1)
        c = int(np.argmax(d))
        n = np.cross(ab, p[:, c] - p[:, a])
        nd = self.basis.nodal_dofs  # (3, Nverts)
        kb = [k for k in range(3) if k != int(np.argmax(np.abs(ab)))]
        kc = int(np.argmax(np.abs(n)))
        return np.array([*nd[:, a], *nd[kb, b], nd[kc, c]], dtype=np.int64)

    def solve(
        self,
        fixed_facets: np.ndarray | None,
        loads: list[SurfaceLoad],
        solver: str = "auto",
        free_body: bool = False,
    ) -> FEMResult:
        """fixed_facets 를 고정하고 푼다. free_body=True 면 고정면 없이 3-2-1 최소 구속으로 푼다
        (모든 하중·반력을 하중으로 넣어 스스로 평형인 경우. 지지부 특이점이 생기지 않는다)."""
        from skfem import condense

        t0 = time.perf_counter()
        K = self.stiffness()
        f, applied = self.load_vector(loads)
        imbalance = 0.0
        if free_body:
            f, imbalance = self._inertia_relief(f, loads)
            D = self._three_two_one()
        else:
            if fixed_facets is None or len(fixed_facets) == 0:
                raise ValueError("고정할 면이 없습니다")
            D = self.basis.get_dofs(fixed_facets).all()
        Kc, fc, x, I = condense(K, f, D=D)
        n = Kc.shape[0]
        if solver == "auto":
            coarse = 3 * self.mesh.p.shape[1]
            solver = "direct" if n <= 25_000 else "pmg" if coarse <= 60_000 else "amg"  # P1 직접법의 메모리 한도
        if solver == "direct":
            from scipy.sparse.linalg import spsolve

            uI = spsolve(Kc.tocsc(), fc)
        elif solver == "pmg":
            uI = self._solve_pmg(Kc, fc, I)
        else:
            uI = self._solve_amg(Kc, fc, I)
        u = x.copy()
        u[I] = uI
        r = K @ u - f
        reaction = self._component_sum(np.where(np.isin(np.arange(len(u)), D), r, 0.0))
        if free_body:
            u = self._remove_rigid_motion(u)
        res = self._postprocess(u)
        load_mag = float(sum(self._load_size(ld) for ld in loads))
        return FEMResult(
            points=self.tetmesh.points,
            tets=self.tetmesh.tets,
            displacement=res[0],
            von_mises=res[1],
            von_mises_elem_max=res[2],
            max_principal=res[3],
            applied_force=applied,
            reaction_force=reaction,
            n_dofs=int(K.shape[0]),
            solve_seconds=time.perf_counter() - t0,
            solver=solver,
            load_magnitude=load_mag,
            free_body=free_body,
            load_imbalance=imbalance,
        )

    def _solve_pmg(self, Kc, fc, I):
        """2단 p-다중격자 + CG: P2 를 대칭 가우스-자이델로 다듬고, 같은 메쉬의 P1 문제를 직접법으로 푼다.

        얇은 판이 많은 부품(링·소켓)에서 대수 다중격자보다 반복이 훨씬 적다. 메쉬가 커서 P1 직접법이
        부담되면 _solve_amg 를 쓴다."""
        from scipy.sparse.linalg import cg

        if self._pmg is None or not np.array_equal(self._pmg[0], I):
            self._pmg = (I, *self._pmg_preconditioner(Kc, I))
        _, A, M = self._pmg
        u, info = cg(A, fc, M=M, rtol=1e-8, maxiter=1000)
        if info != 0:
            raise RuntimeError(f"반복 해법이 수렴하지 않았습니다 (info={info})")
        return u

    def _pmg_preconditioner(self, Kc, I):
        from pyamg.relaxation.relaxation import gauss_seidel
        from scipy.sparse import coo_matrix
        from scipy.sparse.linalg import LinearOperator, splu

        nd, ed, edges = self.basis.nodal_dofs, self.basis.edge_dofs, self.mesh.edges
        nv = nd.shape[1]
        rows, cols, vals = [], [], []
        for k in range(3):  # 꼭짓점은 그대로, 변 중점은 양끝 평균
            rows += [nd[k], ed[k], ed[k]]
            cols += [np.arange(nv) + k * nv, edges[0] + k * nv, edges[1] + k * nv]
            vals += [np.ones(nv), np.full(edges.shape[1], 0.5), np.full(edges.shape[1], 0.5)]
        P = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(self.basis.N, 3 * nv)).tocsr()
        free = np.isin(nd.ravel(), I)  # 구속된 꼭짓점 자유도는 거친 문제에서도 뺀다
        P = P[I][:, np.flatnonzero(free)]
        A = Kc.tocsr()
        lu = splu((P.T @ A @ P).tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True})

        def cycle(r):
            z = np.zeros_like(r)
            gauss_seidel(A, z, r, sweep="forward")
            z += P @ lu.solve(P.T @ (r - A @ z))
            gauss_seidel(A, z, r, sweep="backward")
            return z

        return A, LinearOperator(A.shape, matvec=cycle, dtype=float)

    def _solve_amg(self, Kc, fc, I):
        import pyamg
        from scipy.sparse.linalg import cg

        X = self.basis.doflocs[:, I]
        comp = np.zeros(len(I), dtype=int)
        for k, idx in enumerate(self.basis.split_indices()):
            comp[np.isin(I, idx)] = k
        B = np.zeros((len(I), 6))
        for k in range(3):
            B[comp == k, k] = 1.0
        x, y, z = X
        # 강체 회전 (근사 영공간)
        B[comp == 0, 3], B[comp == 1, 3] = -y[comp == 0], x[comp == 1]
        B[comp == 1, 4], B[comp == 2, 4] = -z[comp == 1], y[comp == 2]
        B[comp == 0, 5], B[comp == 2, 5] = z[comp == 0], -x[comp == 2]
        ml = pyamg.smoothed_aggregation_solver(Kc.tocsr(), B=B)
        M = ml.aspreconditioner()
        u, info = cg(Kc, fc, M=M, rtol=1e-8, maxiter=3000)
        if info != 0:
            raise RuntimeError(f"반복 해법이 수렴하지 않았습니다 (info={info})")
        return u

    def _postprocess(self, u: np.ndarray):
        from skfem import Basis

        nverts = self.mesh.p.shape[1]
        disp = u[self.basis.nodal_dofs].T  # (N, 3)
        Xv = np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
        bv = Basis(self.mesh, self.element, quadrature=(Xv, np.full(4, 1.0 / 24.0)))
        G = bv.interpolate(u).grad  # (3, 3, nel, 4): ∂u_i/∂x_j
        eps = 0.5 * (G + np.transpose(G, (1, 0, 2, 3)))
        lam, mu = lame(self.E, self.nu)
        tr = eps[0, 0] + eps[1, 1] + eps[2, 2]
        sig = 2 * mu * eps
        for i in range(3):
            sig[i, i] += lam * tr
        s11, s22, s33, s12, s23, s31 = sig[0, 0], sig[1, 1], sig[2, 2], sig[0, 1], sig[1, 2], sig[2, 0]
        vm = np.sqrt(0.5 * ((s11 - s22) ** 2 + (s22 - s33) ** 2 + (s33 - s11) ** 2) + 3 * (s12**2 + s23**2 + s31**2))
        S = np.moveaxis(sig, (0, 1), (-2, -1))  # (nel, 4, 3, 3)
        pmax = np.linalg.eigvalsh(S)[..., -1]
        t = self.mesh.t  # (4, nel)
        cnt = np.bincount(t.ravel(), minlength=nverts)
        vm_n = np.bincount(t.ravel(), weights=vm.T.ravel(), minlength=nverts) / np.maximum(cnt, 1)
        pm_n = np.bincount(t.ravel(), weights=pmax.T.ravel(), minlength=nverts) / np.maximum(cnt, 1)
        return disp, vm_n, vm.max(axis=1), pm_n
