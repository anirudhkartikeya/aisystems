# Minimal QR encoder (byte mode, error correction level M, versions 1-6), after Nayuki's reference algorithm.
ECC_M = [-1, 10, 16, 26, 18, 24, 16]
BLOCKS_M = [-1, 1, 1, 1, 2, 2, 4]

def gf_mul(x, y):
    z = 0
    for i in range(7, -1, -1):
        z = (z << 1) ^ ((z >> 7) * 0x11D)
        z ^= ((y >> i) & 1) * x
    return z & 0xFF

def rs_divisor(deg):
    res = [0] * (deg - 1) + [1]; root = 1
    for _ in range(deg):
        for j in range(len(res)):
            res[j] = gf_mul(res[j], root)
            if j + 1 < len(res): res[j] ^= res[j + 1]
        root = gf_mul(root, 2)
    return res

def rs_remainder(data, div):
    res = [0] * len(div)
    for b in data:
        f = b ^ res.pop(0); res.append(0)
        for i, c in enumerate(div): res[i] ^= gf_mul(c, f)
    return res

def raw_modules(v):
    r = (16 * v + 128) * v + 64
    if v >= 2:
        na = v // 7 + 2; r -= (25 * na - 10) * na - 55
    return r

def encode(text, mask=None):
    data = text.encode()
    for v in range(1, 7):
        ndata = raw_modules(v) // 8 - ECC_M[v] * BLOCKS_M[v]
        if 4 + 8 + 8 * len(data) <= ndata * 8: break
    else:
        raise ValueError("too long")
    bits = [0, 1, 0, 0] + [(len(data) >> i) & 1 for i in range(7, -1, -1)]
    for b in data: bits += [(b >> i) & 1 for i in range(7, -1, -1)]
    bits += [0] * min(4, ndata * 8 - len(bits))
    bits += [0] * (-len(bits) % 8)
    cw = [int("".join(map(str, bits[i:i + 8])), 2) for i in range(0, len(bits), 8)]
    pad = 0xEC
    while len(cw) < ndata: cw.append(pad); pad ^= 0xEC ^ 0x11
    # blocks + ECC + interleave
    nb, ecl = BLOCKS_M[v], ECC_M[v]; raw = raw_modules(v) // 8
    nshort = nb - raw % nb; shortlen = raw // nb
    div = rs_divisor(ecl); blocks = []; k = 0
    for i in range(nb):
        dat = cw[k:k + shortlen - ecl + (0 if i < nshort else 1)]; k += len(dat)
        ecc = rs_remainder(dat, div)
        if i < nshort: dat = dat + [0]
        blocks.append(dat + ecc)
    final = []
    for i in range(len(blocks[0])):
        for j, blk in enumerate(blocks):
            if i != shortlen - ecl or j >= nshort: final.append(blk[i])
    size = v * 4 + 17
    M = [[False] * size for _ in range(size)]; F = [[False] * size for _ in range(size)]
    def setf(x, y, d): M[y][x] = d; F[y][x] = True
    for i in range(size): setf(6, i, i % 2 == 0); setf(i, 6, i % 2 == 0)
    def finder(cx, cy):
        for dy in range(-4, 5):
            for dx in range(-4, 5):
                d = max(abs(dx), abs(dy)); x, y = cx + dx, cy + dy
                if 0 <= x < size and 0 <= y < size: setf(x, y, d not in (2, 4))
    finder(3, 3); finder(size - 4, 3); finder(3, size - 4)
    if v >= 2:
        na = v // 7 + 2; step = (v * 8 + na * 3 + 5) // (na * 4 - 4) * 2
        pos = [6] + sorted([size - 7 - i * step for i in range(na - 1)])
        for i, a in enumerate(pos):
            for j, b in enumerate(pos):
                if (i == 0 and j == 0) or (i == 0 and j == len(pos) - 1) or (i == len(pos) - 1 and j == 0): continue
                for dy in range(-2, 3):
                    for dx in range(-2, 3): setf(a + dx, b + dy, max(abs(dx), abs(dy)) != 1)
    def fmt(mk):
        d = (0 << 3) | mk; rem = d                      # level M = 0
        for _ in range(10): rem = (rem << 1) ^ ((rem >> 9) * 0x537)
        b = ((d << 10) | rem) ^ 0x5412
        g = lambda i: (b >> i) & 1 == 1
        for i in range(6): setf(8, i, g(i))
        setf(8, 7, g(6)); setf(8, 8, g(7)); setf(7, 8, g(8))
        for i in range(9, 15): setf(14 - i, 8, g(i))
        for i in range(8): setf(size - 1 - i, 8, g(i))
        for i in range(8, 15): setf(8, size - 15 + i, g(i))
        setf(8, size - 8, True)
    fmt(0)
    i = 0; right = size - 1
    while right >= 1:
        if right == 6: right = 5
        for vert in range(size):
            for j in range(2):
                x = right - j; up = ((right + 1) & 2) == 0
                y = size - 1 - vert if up else vert
                if not F[y][x] and i < len(final) * 8:
                    M[y][x] = ((final[i >> 3] >> (7 - (i & 7))) & 1) == 1; i += 1
        right -= 2
    masks = [lambda x, y: (x + y) % 2 == 0, lambda x, y: y % 2 == 0, lambda x, y: x % 3 == 0,
             lambda x, y: (x + y) % 3 == 0, lambda x, y: (x // 3 + y // 2) % 2 == 0,
             lambda x, y: x * y % 2 + x * y % 3 == 0, lambda x, y: (x * y % 2 + x * y % 3) % 2 == 0,
             lambda x, y: ((x + y) % 2 + x * y % 3) % 2 == 0]
    def apply(mk):
        out = [row[:] for row in M]
        for y in range(size):
            for x in range(size):
                if not F[y][x] and masks[mk](x, y): out[y][x] = not out[y][x]
        return out
    def penalty(G):
        p = 0
        for rows in (G, [list(c) for c in zip(*G)]):
            for r in rows:
                run = 1
                for k2 in range(1, size + 1):
                    if k2 < size and r[k2] == r[k2 - 1]: run += 1
                    else:
                        if run >= 5: p += run - 2
                        run = 1
        for y in range(size - 1):
            for x in range(size - 1):
                if G[y][x] == G[y][x + 1] == G[y + 1][x] == G[y + 1][x + 1]: p += 3
        dark = sum(map(sum, G)); p += abs(dark * 20 - size * size * 10) // (size * size) * 10
        return p
    best = None
    for mk in (range(8) if mask is None else [mask]):
        fmt(mk); G = apply(mk)
        # re-stamp format bits (apply copies M after fmt)
        sc = penalty(G)
        if best is None or sc < best[0]: best = (sc, mk, G)
    return best[2], v, best[1]

def svg(text, scale=8, quiet=4, dark="#1d1d1b"):
    G, v, mk = encode(text)
    n = len(G); W = (n + 2 * quiet) * scale
    rects = "".join(f'<rect x="{(x + quiet) * scale}" y="{(y + quiet) * scale}" width="{scale}" height="{scale}"/>'
                    for y in range(n) for x in range(n) if G[y][x])
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {W}" width="{W}" height="{W}"><rect width="100%" height="100%" fill="#fff"/><g fill="{dark}" shape-rendering="crispEdges">{rects}</g></svg>', v, mk
