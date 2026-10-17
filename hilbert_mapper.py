#Space filling curve generator
# hilbert_mapper.py

def d2xy(n: int, d: int) -> tuple[int, int]:
    """Maps 1D Hilbert index 'd' to 2D coordinates (x, y) for an n x n grid."""
    t = d
    x = y = 0
    s = 1
    while s < n:
        rx = 1 & (t // 2)
        ry = 1 & (t ^ rx)
        if ry == 0:
            if rx == 1:
                x = s - 1 - x
                y = s - 1 - y
            x, y = y, x
        x += s * rx
        y += s * ry
        t //= 4
        s *= 2
    return x, y

def generate_hilbert_path(order: int) -> list[tuple[int, int]]:
    """Generates the ordered list of 2D coordinates along the Hilbert Curve."""
    grid_size = 1 << order
    total_pixels = grid_size * grid_size
    return [d2xy(grid_size, d) for d in range(total_pixels)]