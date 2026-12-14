"""
MLV analysis pipeline for the ontological-visual link class demonstration.

Computes four visual properties of hand drawings, following the
Bernhardt-Walther Lab Mid-Level Vision Toolbox (MLV / pyMLV):

  1. Medial-axis mirror symmetry  (MAT 'mirror' property: straightness of
     medial-axis branches, scored via fitLineSegments, smoothed, ^10)
  2. Local curvature              (orientation change per unit length,
     log-binned over [0, 90] deg/px)
  3. Contour length               (log-binned over [2, sum(imsize)])
  4. Edge orientation             (8 bins over 180 deg, length-weighted;
     cardinal proportion = horizontal + vertical bins)

Each property is binned into an 8-D vector normalized to proportions of the
total image, exactly mirroring the MLV stats functions
(getOrientationStats / getLengthStats / getCurvatureStats /
getMATpropertyStats).  Where the pyMLV port is incomplete (the MAT chain:
GetConSeg, fitLineSegments, smoothdata, renderLinedrawing), the missing
pieces are ported here directly from the MATLAB sources in
bwlabToronto/MLV_toolbox.

Author: built for Dr. Hadar Karmazyn-Raz's P429 class demo.
"""

import numpy as np
import cv2
from skimage.morphology import skeletonize, medial_axis, remove_small_objects

NUM_BINS = 8

# --------------------------------------------------------------------------
# 1. Form handling: split a scanned page into 4 quadrant drawings
# --------------------------------------------------------------------------

def split_form_page(page_img, label_frac=0.27, margin_frac=0.03):
    """Split a scanned form page (grayscale or BGR) into 4 drawing crops.
    Each quadrant's bottom `label_frac` (the label strip) is removed.
    Returns list of 4 grayscale crops in reading order (1,2,3,4)."""
    if page_img.ndim == 3:
        page_img = cv2.cvtColor(page_img, cv2.COLOR_BGR2GRAY)
    H, W = page_img.shape
    mh, mw = int(H * margin_frac), int(W * margin_frac)
    img = page_img[mh:H - mh, mw:W - mw]
    H, W = img.shape
    crops = []
    for r in range(2):
        for c in range(2):
            q = img[r * H // 2:(r + 1) * H // 2, c * W // 2:(c + 1) * W // 2]
            qh, qw = q.shape
            q = q[0:int(qh * (1 - label_frac)), :].copy()
            # blank the printed quadrant number in the top-left corner
            q[0:int(q.shape[0] * 0.12), 0:int(qw * 0.16)] = 255
            crops.append(q)
    return crops


# --------------------------------------------------------------------------
# 2. Image -> binary strokes -> vectorized line drawing (vecLD)
# --------------------------------------------------------------------------

def _clear_border_components(bw, border=3, band_frac=0.06, span_frac=0.80):
    """Remove connected components that are form-frame lines or scanner
    edges rather than part of the drawing.  Two rules:
      1. the component touches the crop border (within `border` px), or
      2. frame heuristic: the component reaches into the outer `band_frac`
         margin band AND spans more than `span_frac` of the image width or
         height (long straight box edges survive slight scan rotation, so
         rule 1 alone can miss them)."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bw.astype(np.uint8))
    H, W = bw.shape
    edge_labels = set(np.unique(np.concatenate([
        lab[:border, :].ravel(), lab[-border:, :].ravel(),
        lab[:, :border].ravel(), lab[:, -border:].ravel()])))
    edge_labels.discard(0)
    bandH, bandW = int(H * band_frac), int(W * band_frac)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        in_band = (x < bandW or y < bandH or
                   x + w > W - bandW or y + h > H - bandH)
        frame_like = (w > span_frac * W) or (h > span_frac * H)
        if in_band and frame_like:
            edge_labels.add(i)
    if edge_labels:
        bw = bw & ~np.isin(lab, list(edge_labels))
    return bw


def binarize_strokes(gray, min_speck=30, clear_border=True):
    """Mask the drawing from its background: adaptive threshold to a binary
    stroke image (strokes=True), despeckled, form-frame lines removed."""
    g = cv2.GaussianBlur(gray, (3, 3), 0)
    bw = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 35, 12)
    bw = bw.astype(bool)
    if clear_border:
        bw = _clear_border_components(bw)
    bw = remove_small_objects(bw, min_size=min_speck)
    return bw


_NEIGH = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _trace_polylines(skel):
    """Trace a 1-px skeleton into ordered polylines (branches), splitting at
    junctions.  Substitute for MLV's GetConSeg / edgelink."""
    sk = skel.copy()
    H, W = sk.shape
    coords = np.argwhere(sk)
    deg = np.zeros_like(sk, dtype=np.uint8)
    for (y, x) in coords:
        d = 0
        for dy, dx in _NEIGH:
            ny, nx = y + dy, x + dx
            if 0 <= ny < H and 0 <= nx < W and sk[ny, nx]:
                d += 1
        deg[y, x] = d
    junction = (deg >= 3) & sk
    visited_edges = set()
    polylines = []

    def neighbors(y, x):
        for dy, dx in _NEIGH:
            ny, nx = y + dy, x + dx
            if 0 <= ny < H and 0 <= nx < W and sk[ny, nx]:
                yield ny, nx

    def walk(y0, x0, y1, x1):
        """Walk from (y0,x0) through (y1,x1) until endpoint/junction."""
        line = [(y0, x0), (y1, x1)]
        py, px = y0, x0
        cy, cx = y1, x1
        while True:
            if junction[cy, cx] or deg[cy, cx] == 1:
                break
            nxt = [(ny, nx) for ny, nx in neighbors(cy, cx)
                   if (ny, nx) != (py, px)]
            # prefer non-diagonal continuation among unvisited
            nxt = [p for p in nxt
                   if frozenset(((cy, cx), p)) not in visited_edges]
            if not nxt:
                break
            ny, nx = nxt[0]
            visited_edges.add(frozenset(((cy, cx), (ny, nx))))
            line.append((ny, nx))
            py, px, cy, cx = cy, cx, ny, nx
        return line

    starts = [tuple(p) for p in coords if deg[tuple(p)] == 1 or junction[tuple(p)]]
    for (y, x) in starts:
        for ny, nx in neighbors(y, x):
            e = frozenset(((y, x), (ny, nx)))
            if e in visited_edges:
                continue
            visited_edges.add(e)
            polylines.append(walk(y, x, ny, nx))
    # closed loops with no endpoints/junctions
    used = set()
    for pl in polylines:
        used.update(pl)
    for (y, x) in map(tuple, coords):
        if (y, x) in used or deg[y, x] != 2:
            continue
        line = [(y, x)]
        used.add((y, x))
        py, px = y, x
        cy, cx = next(iter(neighbors(y, x)))
        while (cy, cx) != (y, x) and (cy, cx) not in used:
            line.append((cy, cx))
            used.add((cy, cx))
            nxt = [p for p in neighbors(cy, cx) if p != (py, px)]
            if not nxt:
                break
            py, px = cy, cx
            cy, cx = nxt[0]
        if len(line) > 5:
            polylines.append(line)
    return [pl for pl in polylines if len(pl) >= 3]


def _polyline_to_segments(line, step=5):
    """Subsample a traced pixel polyline into straight segments
    [x1,y1,x2,y2] (MLV contour format), approximating the vectorization of
    the line-drawing tracer."""
    pts = np.array([(x, y) for (y, x) in line], dtype=float)
    idx = list(range(0, len(pts), step))
    if idx[-1] != len(pts) - 1:
        idx.append(len(pts) - 1)
    segs = []
    for a, b in zip(idx[:-1], idx[1:]):
        x1, y1 = pts[a]
        x2, y2 = pts[b]
        if (x1, y1) != (x2, y2):
            segs.append([x1, y1, x2, y2])
    return np.array(segs) if segs else None


def image_to_vecLD(gray_or_bw):
    """Full image -> vecLD conversion (mask background, extract major
    contours, vectorize).  Returns (vecLD, strokes_bw)."""
    if gray_or_bw.dtype == bool:
        bw = gray_or_bw
    else:
        bw = binarize_strokes(gray_or_bw)
    skel = skeletonize(bw)
    contours = []
    for line in _trace_polylines(skel):
        segs = _polyline_to_segments(line)
        if segs is not None and len(segs) > 0:
            contours.append(segs)
    vecLD = {
        'imsize': np.array([bw.shape[1], bw.shape[0]]),  # (w, h) like MATLAB
        'numContours': np.array([[len(contours)]]),
        'contours': [contours],
    }
    return vecLD, bw


# --------------------------------------------------------------------------
# 3. Contour properties (orientation, length, curvature) - MLV definitions
# --------------------------------------------------------------------------

def compute_orientation(vecLD):
    vecLD['orientations'] = []
    for c in range(vecLD['numContours'][0][0]):
        con = vecLD['contours'][0][c]
        ori = np.mod(np.degrees(np.arctan2(con[:, 1] - con[:, 3],
                                           con[:, 2] - con[:, 0])), 360)
        vecLD['orientations'].append(ori)
    return vecLD


def compute_length(vecLD):
    vecLD['lengths'] = []
    vecLD['contourLengths'] = []
    for c in range(vecLD['numContours'][0][0]):
        con = vecLD['contours'][0][c]
        val = np.sqrt((con[:, 2] - con[:, 0]) ** 2 + (con[:, 3] - con[:, 1]) ** 2)
        vecLD['lengths'].append(val)
        vecLD['contourLengths'].append(np.sum(val))
    vecLD['contourLengths'] = np.array(vecLD['contourLengths'])
    return vecLD


def compute_curvature(vecLD):
    if 'lengths' not in vecLD:
        vecLD = compute_length(vecLD)
    if 'orientations' not in vecLD:
        vecLD = compute_orientation(vecLD)
    vecLD['curvatures'] = []
    for c in range(vecLD['numContours'][0][0]):
        con = vecLD['contours'][0][c]
        n = con.shape[0]
        if n == 1:
            vecLD['curvatures'].append(np.array([0.0]))
            continue
        curv = np.zeros(n)
        for s in range(n):
            s2 = s - 1 if s == n - 1 else s + 1
            ad = abs(vecLD['orientations'][c][s] - vecLD['orientations'][c][s2])
            if ad > 180:
                ad = 360 - ad
            curv[s] = ad / (vecLD['lengths'][c][s] + 1e-10)
        vecLD['curvatures'].append(curv)
    return vecLD


# ---- stats / binning (following MATLAB getXStats exactly) ----------------

def orientation_stats(vecLD, num_bins=NUM_BINS):
    """Length-weighted histogram of orientations over 8 bins spanning 180
    deg (bin centers 0,22.5,...,157.5).  Returns (norm_hist, bins,
    cardinal_prop)."""
    bwidth = 180 / num_bins
    bins = np.arange(0, 180, bwidth)
    hist = np.zeros(num_bins)
    for c in range(vecLD['numContours'][0][0]):
        for s in range(len(vecLD['orientations'][c])):
            ori = (vecLD['orientations'][c][s] + bwidth / 2) % 180 - bwidth / 2
            b = int(np.floor((ori + bwidth / 2) / bwidth)) % num_bins
            hist[b] += vecLD['lengths'][c][s]
    total = hist.sum()
    norm = hist / total if total > 0 else hist
    # cardinal = horizontal (0 deg) + vertical (90 deg) bins
    cardinal = norm[0] + norm[num_bins // 2]
    return norm, bins, cardinal


def length_stats(vecLD, num_bins=NUM_BINS):
    """Log-spaced bins of contour lengths over [2, sum(imsize)], weighted by
    contour length (MATLAB getLengthStats)."""
    minmax = np.array([2, np.sum(vecLD['imsize'])])
    logmm = np.log10(minmax + 1)
    bw = (logmm[1] - logmm[0]) / num_bins
    bounds = logmm[0] + bw * np.arange(num_bins + 1)
    bins = 10 ** (bounds[1:] - bw / 2) - 1
    hist = np.zeros(num_bins)
    logL = np.log10(vecLD['contourLengths'] + 1)
    for c in range(vecLD['numContours'][0][0]):
        b = np.searchsorted(bounds[1:], logL[c], side='right')
        b = min(b, num_bins - 1)
        hist[b] += vecLD['contourLengths'][c]
    total = hist.sum()
    norm = hist / total if total > 0 else hist
    return norm, bins


def curvature_stats(vecLD, num_bins=NUM_BINS):
    """Log-spaced bins of segment curvature over [0, 90] deg/px, weighted by
    segment length (MATLAB getCurvatureStats)."""
    minmax = np.array([0, 90])
    logmm = np.log10(minmax + 1)
    bw = (logmm[1] - logmm[0]) / num_bins
    bounds = logmm[0] + bw * np.arange(num_bins + 1)
    bins = 10 ** (bounds[1:] - bw / 2) - 1
    hist = np.zeros(num_bins)
    for c in range(vecLD['numContours'][0][0]):
        logC = np.log10(np.asarray(vecLD['curvatures'][c]) + 1)
        for s in range(len(logC)):
            b = np.searchsorted(bounds[1:], logC[s], side='right')
            b = min(b, num_bins - 1)
            hist[b] += vecLD['lengths'][c][s]
    total = hist.sum()
    norm = hist / total if total > 0 else hist
    return norm, bins


# --------------------------------------------------------------------------
# 4. Medial-axis mirror symmetry (MAT chain, ported from MATLAB MLV)
# --------------------------------------------------------------------------

def _smoothdata(x, window=3):
    """MATLAB smoothdata(...,'movmean',w)."""
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return x
    out = np.empty_like(x)
    half = window // 2
    for i in range(len(x)):
        lo, hi = max(0, i - half), min(len(x), i + half + 1)
        out[i] = np.mean(x[lo:hi])
    return out


def _dist_from_line_segment(XY):
    """Port of getDistanceFromLineSegment.m: mean distance of interior
    points from the chord between first and last point."""
    n = XY.shape[0]
    if n <= 2:
        return 0.0
    x1, y1 = XY[0]
    x2, y2 = XY[-1]
    mx, my = x1 - x2, y1 - y2
    if my != 0:
        b = -mx / my
        c = -(x1 + b * y1)
        d = np.abs(XY[1:-1, 0] + b * XY[1:-1, 1] + c) / np.sqrt(1 + b * b)
        return float(np.mean(d))
    return float(np.mean(np.abs(XY[1:-1, 1] - y1)))


def _fit_line_segments_scores(XY, thresh=1.0):
    """Port of fitLineSegments.m: greedily fit straight segments to the
    branch; score each point 1-1/N where N = points in its segment.
    Long straight (symmetric-axis) stretches -> scores near 1."""
    n = XY.shape[0]
    scores = np.zeros(n)
    if n < 3:
        return scores
    seg_spans = []
    start, t = 0, 2
    while t < n:
        still = True
        while still:
            d = _dist_from_line_segment(XY[start:t + 1])
            if d > thresh or t >= n - 1:
                still = False
                end = n if n - 1 - t <= 1 else t
                seg_spans.append((start, end))
                start = end - 1
                t = start + 2
            else:
                t += 1
        if start >= n - 2:
            break
    counter = 0
    for (a, b) in seg_spans:
        N = b - a
        scores[counter:counter + N] = 1 - 1 / max(N, 1)
        counter += N - 1
    return scores


def compute_mirror(vecLD, strokes_bw, prune_frac=0.025):
    """Medial-axis mirror symmetry, following computeAllMATfromVecLD:
    MAT of the drawing image -> branch straightness scores (fitLineSegments)
    -> smooth (movmean 3) -> ^10 -> map to nearest contour points ->
    8-bin histogram over [0,1], length-weighted (getMATpropertyStats).
    Returns (norm_hist, bins, mean_score, skel_scores_img)."""
    from scipy.spatial import cKDTree
    H, W = strokes_bw.shape
    # MAT skeleton of the space bounded by the contours (distance to strokes)
    interior = ~strokes_bw
    skel, dist = medial_axis(interior, return_distance=True)
    # prune: drop tiny branches (area_threshold as in MATLAB) and border FX
    area_thr = max(int(prune_frac * max(H, W)), 1)
    # remove skeleton in the far background: keep only medial axis whose
    # radius is small relative to image (i.e., between-contour structure)
    skel = skel & (dist < 0.5 * max(H, W))
    skel = remove_small_objects(skel, min_size=area_thr)
    branches = _trace_polylines(skel)
    score_img = np.zeros((H, W))
    sk_pts, sk_scores = [], []
    for line in branches:
        XY = np.array([(x, y) for (y, x) in line], dtype=float)
        sc = _fit_line_segments_scores(XY)
        sc = _smoothdata(sc, 3) ** 10          # MATLAB: smooth, then ^10
        for (px, py), s in zip(XY, sc):
            score_img[int(py), int(px)] = s
            sk_pts.append((px, py))
            sk_scores.append(s)
    # map skeleton scores to contour segments (nearest skeleton point)
    mirror_per_contour = []
    if sk_pts:
        tree = cKDTree(np.array(sk_pts))
        sk_scores = np.array(sk_scores)
        for c in range(vecLD['numContours'][0][0]):
            con = vecLD['contours'][0][c]
            mids = np.column_stack([(con[:, 0] + con[:, 2]) / 2,
                                    (con[:, 1] + con[:, 3]) / 2])
            _, idx = tree.query(mids)
            mirror_per_contour.append(sk_scores[idx])
    else:
        for c in range(vecLD['numContours'][0][0]):
            mirror_per_contour.append(np.zeros(vecLD['contours'][0][c].shape[0]))
    vecLD['mirror'] = mirror_per_contour
    # getMATpropertyStats: 8 bins over [0,1], weighted by segment length
    bounds = np.linspace(0, 1, NUM_BINS + 1)
    bins = (bounds[:-1] + bounds[1:]) / 2
    hist = np.zeros(NUM_BINS)
    wsum, wtot = 0.0, 0.0
    for c in range(vecLD['numContours'][0][0]):
        vals = mirror_per_contour[c]
        for s in range(len(vals)):
            b = min(int(vals[s] * NUM_BINS), NUM_BINS - 1)
            w = vecLD['lengths'][c][s]
            hist[b] += w
            wsum += vals[s] * w
            wtot += w
    total = hist.sum()
    norm = hist / total if total > 0 else hist
    mean_score = wsum / wtot if wtot > 0 else 0.0
    return norm, bins, mean_score, score_img


# --------------------------------------------------------------------------
# 5. Full per-drawing analysis
# --------------------------------------------------------------------------

def analyze_drawing(gray):
    """Run the full 4-property analysis on one cropped drawing (grayscale
    np.uint8 or bool strokes).  Returns dict with 8-D normalized vectors,
    summary scalars, and intermediate images for display."""
    vecLD, bw = image_to_vecLD(gray)
    if vecLD['numContours'][0][0] == 0:
        return None
    vecLD = compute_length(vecLD)
    vecLD = compute_orientation(vecLD)
    vecLD = compute_curvature(vecLD)

    ori_hist, ori_bins, cardinal = orientation_stats(vecLD)
    len_hist, len_bins = length_stats(vecLD)
    cur_hist, cur_bins = curvature_stats(vecLD)
    mir_hist, mir_bins, mir_mean, _ = compute_mirror(vecLD, bw)

    # summary scalars (step 2C): length-weighted means + cardinal proportion
    w = np.concatenate([np.asarray(vecLD['lengths'][c])
                        for c in range(vecLD['numContours'][0][0])])
    curv_all = np.concatenate([np.asarray(vecLD['curvatures'][c]).ravel()
                               for c in range(vecLD['numContours'][0][0])])
    avg_curv = float(np.average(curv_all, weights=w)) if w.sum() else 0.0
    avg_len = float(np.mean(vecLD['contourLengths']))

    return {
        'vectors': {
            'mirror': mir_hist.tolist(),
            'curvature': cur_hist.tolist(),
            'length': len_hist.tolist(),
            'orientation': ori_hist.tolist(),
        },
        'bins': {
            'mirror': mir_bins.tolist(),
            'curvature': cur_bins.tolist(),
            'length': len_bins.tolist(),
            'orientation': ori_bins.tolist(),
        },
        'summary': {
            'avg_mirror': mir_mean,
            'avg_curvature': avg_curv,
            'avg_length': avg_len,
            'prop_cardinal': float(cardinal),
        },
        'n_contours': int(vecLD['numContours'][0][0]),
        'total_contour_len': float(np.sum(vecLD['contourLengths'])),
        '_vecLD': vecLD,
        '_bw': bw,
    }


def zscore_dataset(records, keys=('avg_mirror', 'avg_curvature',
                                  'avg_length', 'prop_cardinal')):
    """Z-score the summary scalars across the entire dataset (step 2C).
    records: list of dicts with ['summary'].  Adds ['z'] in place."""
    for k in keys:
        vals = np.array([r['summary'][k] for r in records], dtype=float)
        mu, sd = vals.mean(), vals.std()
        for r, v in zip(records, vals):
            r.setdefault('z', {})[k] = float((v - mu) / sd) if sd > 0 else 0.0
    return records
