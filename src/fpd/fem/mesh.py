"""OCC(CadQuery) 형상 → Gmsh 사면체 메쉬."""

from __future__ import annotations

import os
import tempfile
import threading
from dataclasses import dataclass

import numpy as np

_GMSH_LOCK = threading.Lock()  # gmsh 는 전역 상태라 동시에 하나만


@dataclass
class TetMesh:
    points: np.ndarray  # (N, 3) mm
    tets: np.ndarray  # (M, 4) 0-기반

    @property
    def n_nodes(self) -> int:
        return len(self.points)

    @property
    def n_tets(self) -> int:
        return len(self.tets)


@dataclass(frozen=True)
class Refinement:
    """핀 구멍 둘레 등 z 축 원기둥 영역을 촘촘하게."""

    center: tuple[float, float]
    radius: float
    size: float
    z_range: tuple[float, float] | None = None  # None 이면 z 전체, 아니면 이 구간만


def mesh_occ_shape(shape, size: float, refinements: tuple[Refinement, ...] = (), min_size: float | None = None) -> TetMesh:
    """CadQuery/OCP 형상을 1차 사면체로 메쉬한다 (2차 요소는 scikit-fem 쪽에서 P2 로 올림)."""
    import gmsh

    with _GMSH_LOCK:
        fd, path = tempfile.mkstemp(suffix=".brep")
        os.close(fd)
        try:
            shape.exportBrep(path)
            # interruptible=False: 작업 스레드(창 프로그램)에서도 시그널 처리기 설치 없이 동작
            gmsh.initialize(["-noenv"], readConfigFiles=False, interruptible=False)
            try:
                gmsh.option.setNumber("General.Terminal", 0)
                gmsh.model.add("part")
                gmsh.model.occ.importShapes(path)
                gmsh.model.occ.synchronize()
                gmsh.option.setNumber("Mesh.MeshSizeMax", size)
                gmsh.option.setNumber("Mesh.MeshSizeMin", min_size or min([size] + [r.size for r in refinements]))
                gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 12)
                gmsh.option.setNumber("Mesh.Algorithm3D", 1)
                gmsh.option.setNumber("Mesh.Optimize", 1)
                fields_ = []
                for r in refinements:
                    t = gmsh.model.mesh.field.add("Cylinder")
                    gmsh.model.mesh.field.setNumber(t, "Radius", r.radius)
                    gmsh.model.mesh.field.setNumber(t, "XCenter", r.center[0])
                    gmsh.model.mesh.field.setNumber(t, "YCenter", r.center[1])
                    z0, z1 = r.z_range or (-1000.0, 1000.0)
                    gmsh.model.mesh.field.setNumber(t, "ZCenter", 0.5 * (z0 + z1))
                    gmsh.model.mesh.field.setNumber(t, "XAxis", 0.0)
                    gmsh.model.mesh.field.setNumber(t, "YAxis", 0.0)
                    gmsh.model.mesh.field.setNumber(t, "ZAxis", 0.5 * (z1 - z0))  # 축 벡터 = 반길이
                    gmsh.model.mesh.field.setNumber(t, "VIn", r.size)
                    gmsh.model.mesh.field.setNumber(t, "VOut", size)
                    fields_.append(t)
                if fields_:
                    mn = gmsh.model.mesh.field.add("Min")
                    gmsh.model.mesh.field.setNumbers(mn, "FieldsList", fields_)
                    gmsh.model.mesh.field.setAsBackgroundMesh(mn)
                gmsh.model.mesh.generate(3)
                tags, coords, _ = gmsh.model.mesh.getNodes()
                etypes, _, enodes = gmsh.model.mesh.getElements(3)
            finally:
                gmsh.finalize()
        finally:
            try:
                os.remove(path)
            except OSError:
                pass
    tet_idx = [i for i, et in enumerate(etypes) if et == 4]
    if not tet_idx:
        raise RuntimeError("Gmsh 가 사면체 메쉬를 만들지 못했습니다 (형상이 닫힌 솔리드인지 확인)")
    tets_tags = np.asarray(enodes[tet_idx[0]], dtype=np.int64).reshape(-1, 4)
    pts = np.asarray(coords, dtype=float).reshape(-1, 3)
    lookup = np.full(int(tags.max()) + 1, -1, dtype=np.int64)
    lookup[np.asarray(tags, dtype=np.int64)] = np.arange(len(tags))
    tets = lookup[tets_tags]
    used = np.unique(tets)  # 표면/선에만 쓰인 노드 제거
    remap = np.full(len(pts), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return TetMesh(points=pts[used], tets=remap[tets])
