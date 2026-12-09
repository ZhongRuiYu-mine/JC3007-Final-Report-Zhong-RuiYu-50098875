""".map parser for the MovingAI benchmark format, plus an inventory scan.

Format (Sturtevant's benchmark collection):
    type octile
    height H
    width W
    map
    <H rows of W characters>
where '.' is passable and '@' or 'T' are obstacles. Some versions carry a leading
"version 1" / "type" / "height" / "width" ordering; the parser handles the key/value
header generally rather than assuming a fixed order.
"""
import io
import os
import zipfile

ROOT = os.path.abspath(os.path.dirname(__file__))


def parse_map_bytes(data):
    """Return (grid, meta). grid is uint8 with 1 = blocked."""
    text = data.decode("utf-8", "ignore")
    lines = text.splitlines()
    meta = {}
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.lower() == "map":
            i += 1
            break
        if line:
            parts = line.split()
            if len(parts) == 2:
                meta[parts[0].lower()] = parts[1]
            elif len(parts) == 1:
                meta[parts[0].lower()] = True
        i += 1
    H = int(meta.get("height", 0))
    W = int(meta.get("width", 0))
    rows = lines[i:i + H]
    if len(rows) < H:
        H = len(rows)
    W = min(W, min((len(r) for r in rows), default=0)) if rows else W
    grid = [[1 if ch in "@T" else 0 for ch in row[:W]] for row in rows[:H]]
    return grid, meta


def parse_map_file(path):
    if path.endswith(".zip"):
        raise ValueError("use iter_maps_in_zip")
    with open(path, "rb") as fh:
        return parse_map_bytes(fh.read())


def iter_maps_in_zip(path, limit=None):
    n = 0
    with zipfile.ZipFile(path) as z:
        for name in sorted(z.namelist()):
            if not name.lower().endswith(".map"):
                continue
            yield name, parse_map_bytes(z.read(name))[0]
            n += 1
            if limit and n >= limit:
                return


def main():
    base = os.path.join(ROOT, "_lit", "movingai")
    print(f'{"archive":>34} {"maps":>6} {"size range":>16} {"blocked frac":>14}')
    for name in sorted(os.listdir(base)):
        if not name.endswith(".zip"):
            continue
        sizes = []
        fracs = []
        k = 0
        with zipfile.ZipFile(os.path.join(base, name)) as z:
            for entry in sorted(z.namelist()):
                if not entry.lower().endswith(".map"):
                    continue
                g, meta = parse_map_bytes(z.read(entry))
                k += 1
                sizes.append((len(g), len(g[0]) if g else 0))
                tot = sum(len(r) for r in g)
                blocked = sum(sum(r) for r in g)
                fracs.append(blocked / max(tot, 1))
        if sizes:
            lo = min(sizes, key=lambda s: s[0] * s[1])
            hi = max(sizes, key=lambda s: s[0] * s[1])
            print(f'{name:>34} {k:>6} '
                  f'{str(lo[0])+"x"+str(lo[1]):>7} - {str(hi[0])+"x"+str(hi[1]):>7} '
                  f'{min(fracs):.3f}-{max(fracs):.3f}')


if __name__ == "__main__":
    main()
