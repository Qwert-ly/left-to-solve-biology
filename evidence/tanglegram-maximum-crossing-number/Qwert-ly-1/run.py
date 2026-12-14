"""Mixed-radix tanglegram. The first output line encodes both trees and an optimal layout."""

import base64
import itertools
import json
import math
import zlib
from hashlib import shake_256

import numpy as np

RADIX = [2] * 3 + [3] + [2] * 11
N = math.prod(RADIX)
TRIPLES = list(itertools.permutations(range(3)))


def signs(width, start, stop):
    bits = (np.arange(start, stop)[:, None] >> np.arange(width)) & 1
    return (1 - 2 * bits).astype(np.int16)


def walsh(labels, width):
    return np.array(
        [[1 - 2 * ((i & j).bit_count() % 2) for j in range(width)] for i in labels],
        dtype=np.int16,
    )


def exhaustive(a, fixed):
    # Simultaneous sign reversal always permits fixing row 0. For binary
    # character tables, translation fixes the next log2(width) rows too.
    free = len(a) - fixed
    best = -1
    for start in range(0, 1 << free, 512):
        vectors = signs(free, start, min(1 << free, start + 512))
        dots = vectors @ a[fixed:] + a[:fixed].sum(axis=0, dtype=np.int16)
        scores = np.abs(dots).sum(axis=1)
        i = scores.argmax()
        if scores[i] > best:
            best = int(scores[i])
            witness = np.r_[np.ones(fixed, dtype=np.int16), vectors[i]]
    return witness, best


def square32():
    h = walsh(range(16), 16)
    x = signs(16, 0, 1 << 15)
    v, indices = np.unique(np.abs(x @ h), axis=0, return_index=True)
    assert len(v) == 2261
    best = -1
    for i, u in enumerate(v):
        # |a+b|+|a-b| = 2 max(|a|,|b|) for the two Walsh halves.
        scores = 2 * np.maximum(u, v).sum(axis=1)
        j = scores.argmax()
        if scores[j] > best:
            best = int(scores[j])
            witness = np.r_[x[indices[i]], x[indices[j]]]
    assert best == 160
    return walsh(range(32), 32), witness, best


def oriented(a, x, score):
    dots = x @ a
    assert int(np.abs(dots).sum()) == score
    # Put the matrix in a convention where all-positive signs are optimal.
    return a * x[:, None] * np.where(dots < 0, -1, 1).astype(np.int16)


def tables():
    bases = {}
    for m in (1, 2, 4, 8):
        a = signs(m, 0, 1 << (m - 1)).T
        bases[m] = oriented(a, *exhaustive(a, 1))
    for p, extra in [
        (9, [356, 184, 499, 119, 387, 474]),
        (10, [47, 350, 668, 472, 936, 306, 773, 97, 928, 709, 619, 216, 51]),
    ]:
        labels = [0] + [1 << i for i in range(p)] + extra
        a = walsh(labels, 1 << p)
        bases[len(labels)] = oriented(a, *exhaustive(a, p + 1))

    bases[32] = oriented(*square32())
    h = walsh(range(64), 64)
    assert np.array_equal(h @ h.T, 64 * np.eye(64, dtype=int))
    # A flat transform gives equality in Cauchy-Schwarz.
    flat = np.array([(-1) ** ((i & (i >> 1) & 21).bit_count()) for i in range(64)])
    bases[64] = oriented(h, flat, 512)

    # Repeated row labels. The multiplicity vector has squared norm 64.
    # Two quadratic functions, with pairs (0,1),(2,3) or (0,1),(2,4).
    w = np.array(
        [
            (-1)
            ** (
                ((i & 1) * ((i >> 1) & 1))
                + (((i >> 2) & 1) * ((i >> (4 if i & 32 else 3)) & 1))
            )
            for i in range(64)
        ]
    )
    assert np.all((h @ w) % 8 == 0)
    c = (h @ w) // 8
    mult = np.abs(c)
    assert mult.sum() == 48 and mult @ mult == 64
    bases[48] = oriented(np.repeat(h, mult, axis=0), np.repeat(np.sign(c), mult), 512)
    # All constituent optima are attained at the same column signs.
    bases[96] = np.vstack((bases[64], np.tile(bases[32], (1, 2))))
    bases[128] = np.tile(bases[64], (2, 1))
    return bases


def triple_layer(rows, cols):
    # Rejection sampling maps each retained byte to one of six permutations.
    stream = shake_256(b"Qwert-ly tanglegram 49152 v1").digest(2 * rows * cols)
    ids = np.array([b % 6 for b in stream if b < 252][: rows * cols]).reshape(
        rows, cols
    )
    small = []
    for pi in TRIPLES:
        block = np.zeros((2, 2), dtype=np.int16)
        for a, b in itertools.combinations(range(3), 2):
            block[int(b == 2), int(max(pi[a], pi[b]) == 2)] += (
                1 if pi[a] < pi[b] else -1
            )
        small.append(block)
    mat = np.array(small)[ids].transpose(0, 2, 1, 3).reshape(2 * rows, 2 * cols)
    x, score = exhaustive(mat, 1)
    y = np.where(x @ mat < 0, -1, 1)
    assert x @ mat @ y == score
    return ids, x, y, score


def construct():
    bases = tables()
    layers, flips_l, flips_r, scores = [], [], [], []
    for i, r in enumerate(RADIX):
        m, n = math.prod(RADIX[:i]), math.prod(RADIX[i + 1 :])
        if r == 3:
            layer, x, y, score = triple_layer(m, n)
        else:
            a = bases[min(m, n)]
            assert max(m, n) % a.shape[1] == 0
            a = np.tile(a, (1, max(m, n) // a.shape[1]))
            if m > n:
                a = a.T
            assert a.shape == (m, n)
            layer = (a < 0).astype(np.int8)
            x, y, score = [1] * m, [1] * n, int(a.sum())
        layers.append(layer.tolist())
        flips_l.append(x)
        flips_r.append(y)
        scores.append(score)
    match = []
    for digits in itertools.product(*(range(r) for r in RADIX)):
        right = 0
        # Strip x from the right, building y in right-tree traversal order.
        prefix = len(match)
        for i in reversed(range(len(RADIX))):
            r = RADIX[i]
            prefix //= r
            code = layers[i][prefix][right]
            val = TRIPLES[code][digits[i]] if r == 3 else digits[i] ^ code
            right = r * right + val
        match.append(right)
    assert sorted(match) == list(range(N))
    return match, flips_l, flips_r, scores


def tree(radices, choices):
    parent = [-1] * (2 * N - 1)
    flips = []
    children = []

    def join(a, b, s):
        assert a < b
        node = N + len(children)
        children.append((a, b))
        parent[a] = parent[b] = node
        if s < 0:
            flips.append(node)
        return node

    def build(i, prefix):
        if i == len(radices):
            return prefix
        r = radices[i]
        nodes = [build(i + 1, r * prefix + j) for j in range(r)]
        if r == 2:
            return join(*nodes, choices[i][prefix])
        # All children here are internal. The cherry is allocated last,
        # so reverse the root's default ascending-ID order for ((0,1),2).
        a = join(nodes[0], nodes[1], choices[i][2 * prefix])
        return join(nodes[2], a, -choices[i][2 * prefix + 1])

    root = build(0, 0)
    assert root == 2 * N - 2 and parent.count(-1) == 1
    swap = set(flips)

    def order(v):
        if v < N:
            yield v
        else:
            a, b = children[v - N]
            if v in swap:
                a, b = b, a
            yield from order(a)
            yield from order(b)

    return parent, flips, list(order(root))


def inversions(xs):
    # Count inversions with a binary indexed tree.
    bit = [0] * (len(xs) + 1)
    count = 0
    for x in reversed(xs):
        i = x
        while i:
            count += bit[i]
            i -= i & -i
        i = x + 1
        while i < len(bit):
            bit[i] += 1
            i += i & -i
    return count


def main():
    matching, x, y, scores = construct()
    left, fl, lo = tree(RADIX, x)
    right, fr, ro = tree(RADIX[::-1], y[::-1])
    pos = [0] * N
    for i, j in enumerate(ro):
        pos[j] = i
    crt = inversions([pos[matching[i]] for i in lo])
    assert 2 * crt + sum(scores) == math.comb(N, 2)
    witness = dict(
        left=left,
        right=right,
        matching=matching,
        flip_left=fl,
        flip_right=fr,
        scores=scores,
    )
    data = json.dumps(witness, separators=(",", ":")).encode("ascii")
    print(
        json.dumps(
            {"zlib_b64": base64.b64encode(zlib.compress(data, 9)).decode("ascii")}
        )
    )
    print(json.dumps({"interval": [str(crt), str(crt)]}))


if __name__ == "__main__":
    main()
