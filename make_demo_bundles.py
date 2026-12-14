#!/usr/bin/env python3
"""Generate a simulated class of 20 student bundles from the 4 real example
drawings (ball, bike, flower, tree), each perturbed (rotation/scale) so every
drawing is a distinct image with a real analysis.  Label spellings vary
("Ball", "a ball", "bicycle") to exercise the normalization step; a few
one-off labels (sunflower, oak, wheel) create the rare tail."""

import os, sys, json, base64, random
import numpy as np, cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlv_pipeline import split_form_page

random.seed(429); np.random.seed(429)

FORM = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'example_student_form.png')
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'demo_bundles')

BASE = {}  # label -> crop
page = cv2.imread(FORM, cv2.IMREAD_GRAYSCALE)
for lab, crop in zip(['ball', 'bike', 'flower', 'tree'], split_form_page(page)):
    # trim 5% off every side so the form's quadrant frame lines are gone
    # BEFORE perturbation (rotation would otherwise pull them inward,
    # where border-clearing can't be relied on)
    h, w = crop.shape
    BASE[lab] = crop[int(h*.05):int(h*.95), int(w*.05):int(w*.95)]

# categories for each base object
CATS = {
    'ball':   dict(manmade=True,  living=False),
    'bike':   dict(manmade=True,  living=False),
    'flower': dict(manmade=False, living=True),
    'tree':   dict(manmade=False, living=True),
}
# label spelling variants (exercise normalization)
VARIANTS = {
    'ball':   ['ball', 'Ball', 'a ball', 'BALL', 'ball '],
    'bike':   ['bike', 'Bike', 'bicycle', 'a bike', 'Bicycle'],
    'flower': ['flower', 'Flower', 'a flower', 'flower', 'FLOWER'],
    'tree':   ['tree', 'Tree', 'a tree', 'tree', 'Tree'],
}
# one-off relabels of the same drawings (the rare tail)
RARE = [('flower', 'sunflower'), ('tree', 'oak'), ('ball', 'wheel')]

def perturb(img):
    h, w = img.shape
    ang = np.random.uniform(-8, 8)
    sc = np.random.uniform(0.9, 1.08)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
    out = cv2.warpAffine(img, M, (w, h), borderValue=255,
                         flags=cv2.INTER_LINEAR)
    # slight brightness/contrast jitter to vary binarization a touch
    out = np.clip(out.astype(float) * np.random.uniform(0.97, 1.03)
                  + np.random.uniform(-4, 4), 0, 255).astype(np.uint8)
    return out

def to_data_url(img):
    ok, buf = cv2.imencode('.png', img)
    return 'data:image/png;base64,' + base64.b64encode(buf).decode('ascii')

os.makedirs(OUT, exist_ok=True)
rare_iter = iter(RARE)
for s in range(1, 21):
    student = f'Student {s:02d}'
    objects = []
    # every student draws a ball and a bike (make them clearly most frequent)
    picks = ['ball', 'bike']
    if s % 2 == 0: picks.append('flower')
    if s % 3 != 0: picks.append('tree')
    labels = [(p, random.choice(VARIANTS[p])) for p in picks]
    if s in (5, 11, 17):                      # three students add a rare label
        labels.append(next(rare_iter))
    for i, (base, raw) in enumerate(labels):
        img = perturb(BASE[base])
        objects.append({
            'id': i + 1,
            'label': raw,
            'label_raw': raw,
            'manmade': CATS[base]['manmade'],
            'living': CATS[base]['living'],
            'image': to_data_url(img),
        })
    with open(os.path.join(OUT, f'bundle_student{s:02d}.json'), 'w') as fh:
        json.dump({'student': student, 'created': '2026-08-13',
                   'objects': objects}, fh)
print(f'wrote 20 bundles to {OUT}')
