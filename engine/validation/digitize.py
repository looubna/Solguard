"""Read marker centres off a scanned line chart by colour. Usage in code: series(img, xs, y_of_px, masks)."""
import numpy as np
from PIL import Image

def load(p):
    return np.asarray(Image.open(p).convert('RGB')).astype(int)

def colour_masks(a):
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return {
        'red': (r > 190) & (g < 120) & (b < 120),
        'blue': (b > 170) & (r < 100) & (g < 170) & (b - r > 90),
        'gray': (r < 110) & (g < 110) & (b < 110) & (abs(r - g) < 25) & (abs(g - b) < 25),
    }

def centre(mask, x, half=5, y0=0, y1=None, min_w=4):
    win = mask[y0:y1, x - half:x + half + 1]
    rows = win.sum(1)
    good = rows >= min_w
    best, cur = None, []
    for i, ok in enumerate(good):
        if ok:
            cur.append(i)
        if (not ok or i == len(good) - 1) and cur:
            w = rows[cur].sum()
            if best is None or w > best[0]:
                best = (w, cur)
            cur = []
    if best is None or len(best[1]) < 4:
        return None
    ys = np.array(best[1])
    return y0 + float((ys * rows[ys]).sum() / rows[ys].sum())
