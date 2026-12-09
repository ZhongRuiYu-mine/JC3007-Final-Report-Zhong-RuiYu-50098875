""".3dmap parser and sub-volume extractor.

Format: a header "voxel D W H" followed by one line per PASSABLE voxel, "x y z".
So the listed coordinates are the free space, and everything else is solid. For
pathfinding this is the inverse of the usual convention and must not be flipped.

These volumes are large (C1 is 1108x647x723, about 5.2e8 cells), so an instance is a
bounded sub-volume around a dense cluster of listed voxels. The extractor
  - finds a dense seed voxel,
  - grows a box of the requested size around it,
  - keeps only the listed voxels inside the box as free,
then reports the box's fill fraction and the size of the largest connected free
component, so an instance that is unusable is rejected before any search runs.
"""
import numpy as np


def read_3dmap(path):
    """Return (sizes, coords) with coords an (N,3) int array of passable voxels."""
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        header = fh.readline().split()
        if not header or header[0] != "voxel":
            raise ValueError(f"unexpected header: {header[:4]}")
        # the header order is (d, w, h) by convention; only the total matters here
        sizes = tuple(int(x) for x in header[1:4])
        data = np.fromstring(fh.read(), dtype=np.int64, sep=" ")
    if data.size % 3 != 0:
        data = data[: data.size - data.size % 3]
    coords = data.reshape(-1, 3)
    return sizes, coords


def extract_box(coords, size, rng, tries=40):
    """A size^3 box containing many free voxels, verified to hold a big component.

    Returns (free_bool_array, origin, component_size) or None.
    """
    if len(coords) == 0:
        return None
    lo = coords.min(axis=0)
    hi = coords.max(axis=0)
    half = size // 2
    for _ in range(tries):
        seed = coords[rng.integers(len(coords))]
        origin = np.maximum(lo, np.minimum(seed - half, hi - size + 1))
        origin = origin.astype(np.int64)
        sel = np.all((coords >= origin) & (coords < origin + size), axis=1)
        sub = coords[sel] - origin
        free = np.zeros((size, size, size), dtype=np.uint8)
        free[sub[:, 0], sub[:, 1], sub[:, 2]] = 1
        comp = largest_component_3d(free)
        if comp >= 200:
            return free, origin, comp
    return None


def largest_component_3d(free):
    from collections import deque
    seen = np.zeros_like(free, dtype=bool)
    best = 0
    idx = np.argwhere(free == 1)
    NB = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)
          if (a, b, c) != (0, 0, 0)]
    for s in idx:
        s = (int(s[0]), int(s[1]), int(s[2]))
        if seen[s]:
            continue
        n = 0
        q = deque([s])
        seen[s] = True
        while q:
            u = q.popleft()
            n += 1
            for o in NB:
                v = (u[0] + o[0], u[1] + o[1], u[2] + o[2])
                if 0 <= v[0] < free.shape[0] and 0 <= v[1] < free.shape[1] \
                        and 0 <= v[2] < free.shape[2] \
                        and free[v] and not seen[v]:
                    seen[v] = True
                    q.append(v)
        if n > best:
            best = n
    return best


def inventory(files):
    print(f'{"file":>16} {"header (d,w,h)":>20} {"listed voxels":>14} '
          f'{"box fill":>9} {"component":>10}')
    for p in files:
        try:
            sizes, coords = read_3dmap(p)
        except Exception as e:
            print(f'{p:>16}  FAILED {e!r}')
            continue
        rng = np.random.default_rng(0)
        got = extract_box(coords, 32, rng)
        if got is None:
            print(f'{p:>16} {str(sizes):>20} {len(coords):>14}   no usable box')
            continue
        free, origin, comp = got
        print(f'{p:>16} {str(sizes):>20} {len(coords):>14} '
              f'{free.mean():>9.4f} {comp:>10}')


if __name__ == "__main__":
    import glob
    import os
    names = sorted(glob.glob("*.3dmap"), key=lambda s: os.path.getsize(s))
    print(f'{len(names)} .3dmap files found\n')
    inventory(names[:14])
