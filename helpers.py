import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

def downsample(img, f):
        '''Block-average downsample by an integer factor f (2D or 3D arrays).'''
        if f == 1:
            return img
        H, W = img.shape[0] - img.shape[0] % f, img.shape[1] - img.shape[1] % f
        x = img[:H, :W].astype(np.float32)
        x = x.reshape(H // f, f, W // f, f, *img.shape[2:]).mean(axis=(1, 3))
        return x.astype(img.dtype)

def rgb_to_hsv(img):
    '''uint8 RGB (H,W,3) -> H in degrees [0,360), S and V in [0,1].'''
    x = img.astype(np.float32) / 255.0
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    mx, mn = x.max(axis=-1), x.min(axis=-1)
    delta = mx - mn

    h = np.zeros_like(mx)
    nz = delta > 0
    r_max = nz & (mx == r)
    g_max = nz & (mx == g) & ~r_max
    b_max = nz & ~r_max & ~g_max
    h[r_max] = ((g - b)[r_max] / delta[r_max]) % 6
    h[g_max] = (b - r)[g_max] / delta[g_max] + 2
    h[b_max] = (r - g)[b_max] / delta[b_max] + 4
    h *= 60.0

    s = np.where(mx > 0, delta / np.maximum(mx, 1e-6), 0.0)
    return h, s, mx

def filter2d(img, kernel):
    '''Same-size 2D correlation (like cv2.filter2D) with edge padding,
    computed by adding up shifted copies of the image - one per kernel entry.'''
    kernel = np.asarray(kernel, dtype=np.float32)
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(img.astype(np.float32), ((ph, ph), (pw, pw)), mode='edge')
   
    windows = sliding_window_view(padded, (kh, kw))
    return np.einsum("ijkl,kl->ij", windows, kernel)


def erode(mask, k):
    return filter2d(mask, np.ones((k, k))) > k * k - 0.5   # every pixel in the k×k window is set


def dilate(mask, k):
    return filter2d(mask, np.ones((k, k))) > 0.5           # any pixel in the k×k window is set

def hue_in_range(h, hue_range):
    '''True where hue h (degrees) lies in [lo, hi], going counter-clockwise from lo.
    Hue is circular, so ranges may wrap through 0: (340, 20) and (-20, 20) both mean "red".'''
    lo, hi = hue_range
    if hi - lo >= 360:
        return np.ones_like(h, dtype=bool)
    width = (hi - lo) % 360            # arc length of the range, e.g. (340, 20) -> 40
    return (h - lo) % 360 <= width     # angle from lo, measured the same way

def gaussian_blur(img, sigma):
    radius = max(1, int(3 * sigma))
    x = np.arange(-radius, radius + 1)
    k = np.exp(-x**2 / (2 * sigma**2))
    k /= k.sum()
    return filter2d(filter2d(img, k[None, :]), k[:, None])   # separable: rows, then columns


SOBEL_X = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]], dtype=np.float32)
SOBEL_Y = SOBEL_X.T


def sobel(img):
    gx = filter2d(img, SOBEL_X)
    gy = filter2d(img, SOBEL_Y)
    return gx, gy, np.hypot(gx, gy)

def hough_center(edge_y, edge_x, nx, ny, shape, radii):
    '''Each edge pixel votes for the points r pixels along its gradient, r in radii.'''
    H, W = shape
    acc = np.zeros(H * W, dtype=np.float32)
    for r in radii:
        cx = np.round(edge_x + r * nx).astype(int)
        cy = np.round(edge_y + r * ny).astype(int)
        ok = (cx >= 0) & (cx < W) & (cy >= 0) & (cy < H)
        acc += np.bincount(cy[ok] * W + cx[ok], minlength=H * W)
    acc = gaussian_blur(acc.reshape(H, W), 1.0)       # merge votes that land 1px apart
    cy, cx = np.unravel_index(np.argmax(acc), acc.shape)
    return cy, cx, acc

def hough_radius(edge_y, edge_x, nx, ny, cy, cx, radii, min_cos=0.97, n_angle_bins=24):
    dx, dy = cx - edge_x, cy - edge_y
    dist = np.hypot(dx, dy)
    cos = (dx * nx + dy * ny) / np.maximum(dist, 1e-6)   # 1 = gradient aims straight at the centre
    good = cos > min_cos
    dist, dx, dy = dist[good], dx[good], dy[good]

    counts = np.array([np.sum(np.abs(dist - r) <= 1.0) for r in radii])
    r = radii[np.argmax(counts / radii)]

    on_circle = np.abs(dist - r) <= 1.5
    angles = np.arctan2(dy[on_circle], dx[on_circle])
    bins = np.floor((angles + np.pi) / (2 * np.pi) * n_angle_bins).astype(int) % n_angle_bins
    coverage = len(np.unique(bins)) / n_angle_bins
    return r, coverage, counts / radii