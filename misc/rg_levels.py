"""Reasoning Gym anchor configurations shared by generation and benchmarking."""

def countdown(num, mv, mt):
    lo, hi = num if isinstance(num, tuple) else (num, num)
    return dict(min_numbers=lo, max_numbers=hi, min_value=1, max_value=mv, min_target=1, max_target=mt)


def sokoban(grid, boxes, depth):
    return dict(min_w=grid, max_w=grid, min_h=grid, max_h=grid, min_boxes=boxes, max_boxes=boxes,
                max_depth=depth)


def decimal(dp, pr, t):
    return dict(min_num_decimal_places=dp, max_num_decimal_places=dp, precision=pr, min_terms=t, max_terms=t)


def island(rows, cols, isl, sz):
    return dict(min_rows=rows, max_rows=rows, min_cols=cols, max_cols=cols, min_num_islands=isl,
                max_num_islands=isl, min_island_size=sz, max_island_size=sz)


# Table 4 of the paper, levels L1..Ln in order.
LEVELS = {
    "countdown": [countdown(*a) for a in [(3, 20, 80), (3, 40, 150), ((3, 4), 60, 250), (4, 80, 350),
                                         ((4, 5), 100, 500), (5, 120, 800), ((5, 6), 150, 1200),
                                         (6, 180, 2000), (6, 220, 3500), (6, 300, 5000)]],
    "sokoban": [sokoban(*a) for a in [(6, 1, 12), (7, 1, 20), (8, 2, 30), (9, 2, 45), (8, 3, 45),
                                     (10, 4, 65), (10, 6, 80)]],
    "dice": [dict(num_dice=d, max_dice_size=f) for d in (2, 3, 4, 5) for f in (8, 10, 16, 20)],
    "decimal_arithmetic": [decimal(*a) for a in [(4, 8, 4), (4, 12, 6), (6, 12, 6), (6, 18, 10),
                                                (10, 18, 10), (10, 24, 14), (14, 18, 10), (14, 24, 18),
                                                (18, 24, 14)]],
    "largest_island": [island(*a) for a in [(8, 10, 2, 3), (9, 12, 2, 4), (10, 14, 3, 4), (11, 15, 3, 5),
                                           (12, 16, 4, 5), (13, 17, 4, 6), (14, 18, 5, 6), (15, 18, 5, 7),
                                           (15, 18, 6, 6), (15, 18, 6, 7)]],
}

