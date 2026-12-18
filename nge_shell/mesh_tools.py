"""Quad meshes for flat plates: gmsh plates with an optional hole, and distorted structured grids."""
from __future__ import annotations

import numpy as np


def plate_with_hole(Lx, Ly, hole=None, h_far=8.0, h_hole=2.0):
    """Rectangle [0,Lx]x[0,Ly], optional hole (cx, cy, r) or a list of holes. All-quad gmsh mesh,
    CCW about +z; refined to h_hole at every rim, graded to h_far over three radii."""
    holes = [] if hole is None else ([hole] if np.ndim(hole) == 1 else list(hole))
    import gmsh
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("plate")
    occ = gmsh.model.occ
    surf = occ.addRectangle(0, 0, 0, Lx, Ly)
    if holes:
        occ.cut([(2, surf)], [(2, occ.addDisk(cx, cy, 0, r, r)) for cx, cy, r in holes])
    occ.synchronize()
    f = gmsh.model.mesh.field
    if holes:
        rims = {round(2 * np.pi * r, 6) for _, _, r in holes}
        curves = [c for _, c in gmsh.model.getEntities(1) if round(gmsh.model.occ.getMass(1, c), 6) in rims]
        d = f.add("Distance")
        f.setNumbers(d, "CurvesList", curves)
        th = f.add("Threshold")
        f.setNumber(th, "InField", d)
        f.setNumber(th, "SizeMin", h_hole)
        f.setNumber(th, "SizeMax", h_far)
        f.setNumber(th, "DistMin", 0.0)
        f.setNumber(th, "DistMax", 3 * max(r for _, _, r in holes))
        f.setAsBackgroundMesh(th)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    else:
        gmsh.option.setNumber("Mesh.MeshSizeMin", h_far)
        gmsh.option.setNumber("Mesh.MeshSizeMax", h_far)
    gmsh.option.setNumber("Mesh.Algorithm", 8)
    gmsh.option.setNumber("Mesh.RecombineAll", 1)
    gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 2)
    gmsh.model.mesh.generate(2)
    tags, coords, _ = gmsh.model.mesh.getNodes()
    nodes = coords.reshape(-1, 3)
    tag2i = {int(t): i for i, t in enumerate(tags)}
    quads = [np.vectorize(tag2i.get)(c.reshape(-1, 4).astype(int))
             for et, _, c in zip(*gmsh.model.mesh.getElements(2)) if et == 3]
    gmsh.finalize()
    return _clean(nodes, np.vstack(quads))


def distorted_grid(Lx, Ly, nx, ny, jitter, rng):
    """Structured grid with interior nodes moved randomly by up to jitter * spacing."""
    x, y = np.meshgrid(np.linspace(0, Lx, nx + 1), np.linspace(0, Ly, ny + 1), indexing="ij")
    hx, hy = Lx / nx, Ly / ny
    inner = (x > 0) & (x < Lx) & (y > 0) & (y < Ly)
    x = x + inner * rng.uniform(-jitter, jitter, x.shape) * hx
    y = y + inner * rng.uniform(-jitter, jitter, y.shape) * hy
    nodes = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    nid = np.arange((nx + 1) * (ny + 1)).reshape(nx + 1, ny + 1)
    quads = np.array([[nid[i, j], nid[i + 1, j], nid[i + 1, j + 1], nid[i, j + 1]]
                      for i in range(nx) for j in range(ny)])
    return _clean(nodes, quads)


def _clean(nodes, quads):
    used = np.unique(quads)
    remap = -np.ones(len(nodes), int)
    remap[used] = np.arange(len(used))
    nodes, quads = nodes[used], remap[quads]
    X = nodes[quads]
    area = 0.5 * np.cross(X[:, 2] - X[:, 0], X[:, 3] - X[:, 1])[:, 2]
    quads[area < 0] = quads[area < 0][:, ::-1]
    return nodes, quads


def box_beam(L, b, h, holes=(), lines=(), size=5.0, h_hole=None):
    """Closed rectangular hollow section along x: flanges z = 0 and z = h (y in [0, b]), webs
    y = 0 and y = b, open ends. holes: (x, z, r) circular cutouts through both webs. lines:
    (x, "top" | "bottom") straight lines across a flange that the mesh must follow (supports and
    load lines). All-quad gmsh mesh, conforming at the corners; refined to h_hole at the rims."""
    import gmsh
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("box")
    occ = gmsh.model.occ
    bot, top = occ.addRectangle(0, 0, 0, L, b), occ.addRectangle(0, 0, h, L, b)
    webs = []
    for y in (0.0, b):
        w = occ.addRectangle(0, 0, 0, L, h)
        occ.rotate([(2, w)], 0, 0, 0, 1, 0, 0, np.pi / 2)       # xy -> xz plane (z = old y)
        occ.translate([(2, w)], 0, y, 0)
        if holes:
            disks = []
            for x, z, r in holes:
                d = occ.addDisk(x, z, 0, r, r)
                occ.rotate([(2, d)], 0, 0, 0, 1, 0, 0, np.pi / 2)
                occ.translate([(2, d)], 0, y, 0)
                disks.append((2, d))
            w = occ.cut([(2, w)], disks)[0][0][1]
        webs.append(w)
    cuts = [occ.addLine(occ.addPoint(x, 0, h if s == "top" else 0), occ.addPoint(x, b, h if s == "top" else 0))
            for x, s in lines]
    occ.fragment([(2, s) for s in (bot, top, *webs)], [(1, c) for c in cuts])
    occ.synchronize()
    if holes:
        rims = {round(2 * np.pi * r, 6) for _, _, r in holes}
        curves = [c for _, c in gmsh.model.getEntities(1) if round(occ.getMass(1, c), 6) in rims]
        f = gmsh.model.mesh.field
        d = f.add("Distance")
        f.setNumbers(d, "CurvesList", curves)
        th = f.add("Threshold")
        f.setNumber(th, "InField", d)
        f.setNumber(th, "SizeMin", h_hole or size)
        f.setNumber(th, "SizeMax", size)
        f.setNumber(th, "DistMin", 0.0)
        f.setNumber(th, "DistMax", 2 * max(r for _, _, r in holes))
        f.setAsBackgroundMesh(th)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    else:
        gmsh.option.setNumber("Mesh.MeshSizeMin", size)
        gmsh.option.setNumber("Mesh.MeshSizeMax", size)
    gmsh.option.setNumber("Mesh.Algorithm", 8)
    gmsh.option.setNumber("Mesh.RecombineAll", 1)
    gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 2)
    gmsh.model.mesh.generate(2)
    tags, coords, _ = gmsh.model.mesh.getNodes()
    nodes = coords.reshape(-1, 3)
    tag2i = {int(t): i for i, t in enumerate(tags)}
    blocks = list(zip(*gmsh.model.mesh.getElements(2)))
    gmsh.finalize()
    if any(et != 3 for et, _, _ in blocks):
        raise RuntimeError("box_beam: mesh is not all quads")
    quads = np.vstack([np.vectorize(tag2i.get)(c.reshape(-1, 4).astype(int)) for _, _, c in blocks])
    used = np.unique(quads)
    remap = -np.ones(len(nodes), int)
    remap[used] = np.arange(len(used))
    return nodes[used], remap[quads]


def pipe_tee(R, Lm, r, Hb, size=5.0, h_int=None):
    """Mid-surface of a reducing tee: run pipe of radius R along x (x in [-Lm/2, Lm/2]) and a branch
    of radius r < R along z from the run's axis to z = Hb, open ends. All-quad gmsh mesh of the
    fused surface, refined to h_int at the intersection curve. Also returns per element whether it
    lies on the run (True) or the branch (False), for the pressure normals."""
    import gmsh
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("tee")
    occ = gmsh.model.occ
    run = occ.addCylinder(-Lm / 2, 0, 0, Lm, 0, 0, R)
    br = occ.addCylinder(0, 0, 0, 0, 0, Hb, r)
    vol = occ.fuse([(3, run)], [(3, br)])[0]
    # split by y = 0 and z = 0 so no wall is periodic (full-quad recombination needs that)
    big = 2 * (Lm + Hb)
    xz = occ.addRectangle(-big, -big, 0, 2 * big, 2 * big)
    occ.rotate([(2, xz)], 0, 0, 0, 1, 0, 0, np.pi / 2)
    xy = occ.addRectangle(-big, -big, 0, 2 * big, 2 * big)
    occ.fragment(vol, [(2, xz), (2, xy)])
    occ.synchronize()
    walls = [s for _, s in gmsh.model.getEntities(2) if gmsh.model.getType(2, s) != "Plane"]
    planes = [(2, s) for _, s in gmsh.model.getEntities(2) if gmsh.model.getType(2, s) == "Plane"]
    gmsh.model.removeEntities(gmsh.model.getEntities(3))
    gmsh.model.removeEntities(planes, recursive=True)
    # intersection: the curves bounding both a run wall and a branch wall
    def on_run(s):             # branch walls lie within |x| <= r, run walls span the whole length
        x0, _, _, x1, _, _ = gmsh.model.getBoundingBox(2, s)
        return x1 - x0 > 2 * r + 1e-6
    crv = [set(abs(c) for _, c in gmsh.model.getBoundary([(2, s)], oriented=False)) for s in walls]
    run_c = set().union(*[c for c, s in zip(crv, walls) if on_run(s)])
    br_c = set().union(*[c for c, s in zip(crv, walls) if not on_run(s)])
    inter = sorted(run_c & br_c)
    f = gmsh.model.mesh.field
    d = f.add("Distance")
    f.setNumbers(d, "CurvesList", inter)
    f.setNumber(d, "Sampling", 200)
    th = f.add("Threshold")
    f.setNumber(th, "InField", d)
    f.setNumber(th, "SizeMin", 2 * (h_int or size))   # subdivision halves the size
    f.setNumber(th, "SizeMax", 2 * size)
    f.setNumber(th, "DistMin", 0.0)
    f.setNumber(th, "DistMax", 1.5 * r)
    f.setAsBackgroundMesh(th)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.option.setNumber("Mesh.MeshSizeMax", 2 * size)
    gmsh.option.setNumber("Mesh.Algorithm", 6)
    gmsh.option.setNumber("Mesh.RecombineAll", 1)
    gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 1)
    gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 1)   # full-quad recombination refuses the OCC
    gmsh.model.mesh.generate(2)                               # cylinder patches; split every element instead
    tags, coords, _ = gmsh.model.mesh.getNodes()
    nodes = coords.reshape(-1, 3)
    tag2i = {int(t): i for i, t in enumerate(tags)}
    quads, part = [], []
    for s in walls:
        for et, _, c in zip(*gmsh.model.mesh.getElements(2, s)):
            if et != 3:
                gmsh.finalize()
                raise RuntimeError("pipe_tee: mesh is not all quads")
            q = np.vectorize(tag2i.get)(c.reshape(-1, 4).astype(int))
            quads.append(q)
            part.append(np.full(len(q), on_run(s)))
    gmsh.finalize()
    quads, part = np.vstack(quads), np.concatenate(part)
    used = np.unique(quads)
    remap = -np.ones(len(nodes), int)
    remap[used] = np.arange(len(used))
    return nodes[used], remap[quads], part
