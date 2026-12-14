"""Render a per-drawing analysis panel (Step 2B display), in the style of
the MLV example figures: original drawing, per-property colored contours,
8-bin histograms, and a cardinal/oblique pie for orientation."""

import io, base64
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

# dataviz reference palette
INK = '#0b0b0b'; MUTED = '#898781'; GRID = '#e1e0d9'; SURFACE = '#fcfcfb'
C_MIR = '#2a78d6'   # blue     (slot 1)
C_CUR = '#eb6834'   # orange   (slot 2)
C_LEN = '#1baf7a'   # aqua     (slot 3)
C_ORI = '#eda100'   # yellow   (slot 4)
C_CARD = '#e34948'  # red      (slot 8) - cardinal highlight
C_OBL = '#898781'   # muted    - oblique

def _ramp(hex_color):
    return LinearSegmentedColormap.from_list('r', ['#d9d8d2', hex_color])

def _seg_collection(vecLD, values_per_contour, cmap, vmin=None, vmax=None):
    segs, vals = [], []
    for c in range(vecLD['numContours'][0][0]):
        con = vecLD['contours'][0][c]
        v = np.asarray(values_per_contour[c], dtype=float).ravel()
        for s in range(con.shape[0]):
            segs.append([(con[s, 0], con[s, 1]), (con[s, 2], con[s, 3])])
            vals.append(v[s] if s < len(v) else v[-1])
    vals = np.array(vals)
    if vmin is None: vmin = np.nanmin(vals) if len(vals) else 0
    if vmax is None: vmax = np.nanmax(vals) if len(vals) else 1
    lc = LineCollection(segs, cmap=cmap, linewidths=1.4)
    lc.set_array(vals)
    lc.set_clim(vmin, vmax)
    return lc

def render_panel(rec, title=None, dpi=110):
    """rec: output of analyze_drawing() with '_vecLD' and '_bw' present.
    Returns PNG bytes."""
    vecLD = rec['_vecLD']; bw = rec['_bw']
    H, W = bw.shape
    fig = plt.figure(figsize=(13.2, 3.1), dpi=dpi, facecolor=SURFACE)
    gs = fig.add_gridspec(2, 5, height_ratios=[1.35, 1], hspace=0.35,
                          wspace=0.32, left=0.035, right=0.985, top=0.86, bottom=0.14)

    # column 0: original drawing (spans both rows)
    ax0 = fig.add_subplot(gs[:, 0]); ax0.set_facecolor('#f5f4ef')
    ax0.imshow(~bw, cmap='gray', interpolation='nearest')
    ax0.set_xticks([]); ax0.set_yticks([])
    for sp in ax0.spines.values(): sp.set_edgecolor(GRID)
    if title:
        ax0.set_title(title, fontsize=11, color=INK, fontweight='bold', pad=6)

    props = [
        ('Mirror',      'mirror',      C_MIR, vecLD.get('mirror')),
        ('Curvature',   'curvature',   C_CUR, vecLD.get('curvatures')),
        ('Length',      'length',      C_LEN, None),
        ('Orientation', 'orientation', C_ORI, vecLD.get('orientations')),
    ]
    for i, (name, key, color, per_contour) in enumerate(props):
        axT = fig.add_subplot(gs[0, i + 1])
        axB = fig.add_subplot(gs[1, i + 1])
        # ---- top: contours colored by property ----
        axT.set_facecolor(SURFACE)
        if key == 'length':
            per_contour = [np.full(vecLD['contours'][0][c].shape[0],
                                   vecLD['contourLengths'][c])
                           for c in range(vecLD['numContours'][0][0])]
        if key == 'orientation':
            # color cardinal (within 11.25 deg of 0/90) red, oblique gray
            cols = []
            segs = []
            for c in range(vecLD['numContours'][0][0]):
                con = vecLD['contours'][0][c]
                ori = np.mod(vecLD['orientations'][c], 180)
                for s in range(con.shape[0]):
                    segs.append([(con[s,0], con[s,1]), (con[s,2], con[s,3])])
                    d0 = min(ori[s], 180 - ori[s])          # dist to horizontal
                    d90 = abs(ori[s] - 90)                  # dist to vertical
                    cols.append(C_CARD if min(d0, d90) < 11.25 else C_OBL)
            lc = LineCollection(segs, colors=cols, linewidths=1.4)
            axT.add_collection(lc)
        else:
            if key == 'curvature':
                lc = _seg_collection(vecLD, per_contour, _ramp(color), vmin=0,
                                     vmax=np.percentile(np.concatenate(
                                         [np.ravel(p) for p in per_contour]), 95) + 1e-9)
            elif key == 'mirror':
                lc = _seg_collection(vecLD, per_contour, _ramp(color), 0, 1)
            else:
                lc = _seg_collection(vecLD, per_contour, _ramp(color))
            axT.add_collection(lc)
        axT.set_xlim(0, W); axT.set_ylim(H, 0)
        axT.set_xticks([]); axT.set_yticks([])
        for sp in axT.spines.values(): sp.set_edgecolor(GRID)
        axT.set_title(name, fontsize=10.5, color=INK, fontweight='bold', pad=4)

        # ---- bottom: 8-bin histogram ----
        vec = np.asarray(rec['vectors'][key])
        x = np.arange(8)
        if key == 'orientation':
            colors = [C_CARD if b in (0, 4) else C_OBL for b in range(8)]
            axB.bar(x, vec, width=0.92, color=colors, zorder=3)
            axB.set_xticks(x)
            axB.set_xticklabels(['0°','22°','45°','67°','90°','112°','135°','157°'],
                                fontsize=6.5, color=MUTED)
            # cardinal proportion annotation
            axB.text(0.98, 0.92, f"card. {rec['summary']['prop_cardinal']*100:.0f}%",
                     transform=axB.transAxes, ha='right', va='top',
                     fontsize=7.5, color=C_CARD, fontweight='bold')
        else:
            axB.bar(x, vec, width=0.92, color=color, zorder=3)
            axB.set_xticks(x)
            axB.set_xticklabels([str(b) for b in x], fontsize=7, color=MUTED)
        axB.set_ylim(0, max(0.65, vec.max() * 1.15))
        axB.set_yticks([0, 0.5])
        axB.tick_params(colors=MUTED, labelsize=7, length=2)
        axB.grid(axis='y', color=GRID, linewidth=0.6, zorder=0)
        for sp in ['top', 'right']: axB.spines[sp].set_visible(False)
        for sp in ['left', 'bottom']: axB.spines[sp].set_edgecolor(GRID)
        if i == 0:
            axB.set_ylabel('Prop.', fontsize=8, color=MUTED)

    buf = io.BytesIO()
    fig.savefig(buf, format='png', facecolor=SURFACE)
    plt.close(fig)
    return buf.getvalue()

def render_panel_b64(rec, title=None):
    return base64.b64encode(render_panel(rec, title)).decode('ascii')
