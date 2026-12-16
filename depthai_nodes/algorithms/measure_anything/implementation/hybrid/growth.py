"""Ordered LAB growth for the experimental boundary policy.

Use whole breadth-first levels. Competing paths must retain the color of the first seed
to reach a cell, including ties on a single level.
"""

import cv2
import numpy as np


def matching(colors, source, target, limit):
    difference = np.take(colors, source, axis=0) - np.take(colors, target, axis=0)
    return np.einsum("ij,ij->i", difference, difference, dtype=np.int32) < limit


def adjacent(front, steps, owner, colors, limit):
    """Emit cells in discovery order, taking the first qualifying predecessor."""
    candidates = front[:, None] + steps
    places = np.flatnonzero(owner[candidates] < 0)
    target = candidates.ravel()[places]
    origin = owner[front[places // len(steps)]]
    valid = matching(colors, origin, target, limit)
    return first_arrivals(owner, target[valid], origin[valid])


def first_arrivals(owner, target, origin):
    """Assign each unvisited cell to its first valid source in queue order."""
    if not len(target):
        return target
    # Use unvisited cells (-1) for scratch. The smallest arrival number
    # wins. Eight neighbours per cell and four million cells, or 49
    # bridge offsets per source in a 512-source batch, fit in int32. Restore each temporary marker before leaving this level.
    order = np.arange(-len(target) - 1, -1, dtype=np.int32)
    np.minimum.at(owner, target, order)
    first = owner[target] == order
    new = target[first]
    owner[new] = origin[first]
    return new


def bridge(queue, steps, owner, colors, limit, width, height, *, snapshot=False):
    """Try a single gap, only from the original rim. Never measure added cells.

    Earlier jumps can enclose a later source. In the first policy this removes the
    source. The guarded variant snapshots the original rim before any jumps. A source
    too close to the edge prevents closure.
    """
    jump = np.array([dy * width + dx for dy in range(-3, 4) for dx in range(-3, 4)])
    initial = owner.copy() if snapshot else owner
    added = []
    for start in range(0, len(queue), 512):
        batch = queue[start : start + 512]
        open_cell = (initial[batch[:, None] + steps] < 0).any(axis=1)
        batch = batch[open_cell]
        if not len(batch):
            continue
        y, x = np.divmod(batch, width)
        near = (x < 3) | (y < 3) | (x >= width - 3) | (y >= height - 3)
        options = batch[:, None] + jump
        # Suppress invalid offsets. Resolve any near-edge source below in
        # its proper turn, since earlier jumps can cover every neighbor.
        options[near] = batch[near, None]
        places = np.flatnonzero(owner[options] < 0)
        rows = places // len(jump)
        targets = options.ravel()[places]
        keep = matching(colors, owner[batch[rows]], targets, limit)
        if snapshot:
            # Earlier jumps cannot change which sources are exposed.
            if near.any():
                return None
            if keep.any():
                added.append(
                    first_arrivals(owner, targets[keep], owner[batch[rows[keep]]])
                )
            continue
        count = np.bincount(rows[keep], minlength=len(batch))
        targets = targets[keep]
        offset = 0
        # No earlier jump can create new candidates for an empty row.
        # Near-edge rows still need the in-order enclosure check.
        for i in np.flatnonzero(near | (count > 0)):
            site, n = batch[i], count[i]
            if (owner[site + steps] < 0).any():
                if near[i]:
                    return None
                choices = targets[offset : offset + n]
                take = choices[owner[choices] < 0]
                owner[take] = owner[site]
                added.append(take)
            offset += n
    return np.concatenate(added) if added else np.empty(0, dtype=np.intp)


def grow(lab, inner, contrast, *, leak, snapshot=False):
    """Return first four-connected contact, or the closed eight-connected mask.

    None means there is no verified contact (leak mode) or no verified closure (support
    mode). Both cases defer to the frozen image solver.
    """
    h, w = inner.shape
    if (
        lab.shape != (h, w, 3)
        or min(h, w) < 3
        or max(h, w) > 16384
        or h * w > 4_000_000
        or contrast <= 0
        or not inner.any()
        or inner[0].any()
        or inner[-1].any()
        or inner[:, 0].any()
        or inner[:, -1].any()
    ):
        return None
    steps = [-1, 1, -w, w]
    shape = cv2.MORPH_CROSS if leak else cv2.MORPH_RECT
    if not leak:
        steps.extend([-w - 1, -w + 1, w - 1, w + 1])
    steps = np.asarray(steps)
    limit = contrast**2
    colors = lab.reshape(-1, 3).astype(np.int16)
    sites = np.flatnonzero(inner)
    owner = np.full(inner.size, -1, np.int32)
    owner[sites] = sites
    binary = inner.astype(np.uint8)
    core = cv2.erode(binary, cv2.getStructuringElement(shape, (3, 3)))
    front = np.flatnonzero(binary > core)
    layers = []
    closed = None
    while True:
        while len(front):
            y, x = np.divmod(front, w)
            touches = (x == 0) | (x == w - 1) | (y == 0) | (y == h - 1)
            if touches.any():
                return divmod(int(front[touches.argmax()]), w) if leak else None
            if not leak and closed is None:
                layers.append(front)
            front = adjacent(front, steps, owner, colors, limit)
        if leak or closed is not None:
            return closed
        closed = (owner >= 0).reshape(inner.shape)
        front = bridge(
            np.concatenate(layers), steps, owner, colors, limit, w, h, snapshot=snapshot
        )
        if front is None:
            return None
