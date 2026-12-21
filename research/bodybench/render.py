"""Tiny flat-shaded front-view renderer for SMPL-X-topology meshes (matplotlib painter's algorithm)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402

NOSE = 9120  # SMPL-X nose-tip vertex, used to find which way the body faces


def view_axes(verts: np.ndarray) -> tuple[int, int, int, float]:
    """(right, up, depth, sign): up = longest of y/z, depth = the other, sign so the nose points at the viewer."""
    ext = np.ptp(verts, 0)
    up = 1 if ext[1] >= ext[2] else 2
    depth = 3 - up
    sign = 1.0 if verts[NOSE, depth] > verts[:, depth].mean() else -1.0
    return 0, up, depth, sign


def draw(ax, verts: np.ndarray, faces: np.ndarray, x_offset: float = 0.0, color=(0.85, 0.72, 0.62)):
    right, up, depth, sign = view_axes(verts)
    v = verts.copy()
    v[:, up] -= v[:, up].min()
    x = v[:, right] * (-sign if up == 2 else sign)  # mirror so the body's right is on the image left
    y = v[:, up]
    d = v[:, depth] * sign
    tri = faces
    p0, p1, p2 = (np.stack([x[tri[:, k]], y[tri[:, k]], d[tri[:, k]]], 1) for k in range(3))
    n = np.cross(p1 - p0, p2 - p0)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    facing = n[:, 2]
    light = np.clip(np.abs(n @ np.array([0.3, 0.5, 0.8]) / np.linalg.norm([0.3, 0.5, 0.8])), 0.15, 1.0)
    order = np.argsort((p0[:, 2] + p1[:, 2] + p2[:, 2]))
    order = order[np.abs(facing[order]) > 0]
    polys = np.stack([p0[order, :2], p1[order, :2], p2[order, :2]], 1)
    polys[..., 0] += x_offset
    colors = np.array(color)[None] * light[order, None]
    ax.add_collection(PolyCollection(polys, facecolors=colors, edgecolors="none", antialiased=False))
    return y.max()


def row_figure(meshes: list[np.ndarray], faces: np.ndarray, labels: list[str], path, spacing: float = 0.75,
               title: str | None = None, colors=None):
    fig, ax = plt.subplots(figsize=(1.6 * len(meshes) + 1, 4.2), dpi=130)
    top = 0.0
    for i, v in enumerate(meshes):
        h = draw(ax, v, faces, i * spacing, color=(colors[i] if colors else (0.85, 0.72, 0.62)))
        top = max(top, h)
        ax.text(i * spacing, -0.08, labels[i], ha="center", va="top", fontsize=8)
    ax.set_xlim(-spacing / 2, (len(meshes) - 0.5) * spacing)
    ax.set_ylim(-0.25, top + 0.05)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=10)
    fig.savefig(path, bbox_inches="tight", transparent=False, facecolor="white")
    plt.close(fig)
