from helpers import *

class BallParams:
    def __init__(self, hue_range, min_sat, min_chroma, open_size, 
                 r_range, edge_thresh, min_coverage):
        self.hue_range = hue_range
        self.min_sat = min_sat
        self.min_chroma = min_chroma
        self.open_size = open_size
        self.r_range = r_range
        self.edge_thresh = edge_thresh
        self.min_coverage = min_coverage

class BallTracker:
    def __init__(self, bp, scale):
        self.bp = bp
        self.scale = scale

    def mask_ball(self, img):
        h, s, v = rgb_to_hsv(img)
        mask = (
            hue_in_range(h, self.bp.hue_range) 
            & (s >= self.bp.min_sat) 
            & (s * v >= self.bp.min_chroma)
        ) 
        if self.bp.open_size:
            mask = dilate(erode(mask, self.bp.open_size), self.bp.open_size)    # morphological opening
        return mask

    def find_ball(self, frame):
        small = downsample(frame, self.scale)
        mask = self.mask_ball(small, )
        gx, gy, mag = sobel(gaussian_blur(mask.astype(np.float32), 1.0))
        ey, ex = np.nonzero(mag > self.bp.edge_thresh * max(mag.max(), 1e-6))
        if len(ey) == 0:
            return None
        nx, ny = gx[ey, ex] / mag[ey, ex], gy[ey, ex] / mag[ey, ex]
        r_min = self.bp.r_range[0]
        r_max = self.bp.r_range[1]
        radii = np.arange(max(2, r_min // self.scale), r_max // self.scale + 1)
        cy, cx, _ = hough_center(ey, ex, nx, ny, mask.shape, radii)
        r, coverage, _ = hough_radius(ey, ex, nx, ny, cy, cx, radii)
        if coverage < self.bp.min_coverage:
            return None
        # +0.5: pixel (i) of the small image covers full-res pixels [i*scale, (i+1)*scale)
        return float((cx + 0.5) * self.scale), float((cy + 0.5) * self.scale), int(r * self.scale), float(coverage)