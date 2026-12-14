#!/usr/bin/env python3
"""
Process student bundle files into the class-wide dataset for the teacher
dashboard.

Usage:
    python process_bundles.py <bundles_dir> <output_dataset.json>

Each bundle is a JSON file exported by the student collection app:
    { "student": "...", "created": "...",
      "objects": [ { "id": ..., "label": "...", "label_raw": "...",
                     "manmade": true/false, "living": true/false,
                     "image": "data:image/png;base64,..." }, ... ] }

The script:
  1. normalizes labels (same rules as the student app, applied again
     defensively, plus a small editable synonym map below),
  2. runs the MLV visual-property analysis on every drawing,
  3. z-scores the four summary measures across the entire dataset,
  4. selects Step-2B examples (3 drawings for each of the 2 most frequent
     labels; 3 drawings of the rarest labels) and renders their analysis
     panels,
  5. writes one dataset JSON that the teacher dashboard loads.

Requires: numpy, scipy, opencv-python, scikit-image, matplotlib
    pip install numpy scipy opencv-python scikit-image matplotlib
"""

import sys, os, json, glob, base64, re, datetime
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlv_pipeline import analyze_drawing, zscore_dataset
from render_panel import render_panel_b64

# ---------------------------------------------------------------------------
# Label normalization (step added per instructor request):
# lowercase, trim, strip punctuation, collapse spaces, drop leading articles,
# then map through a small synonym table.  The dashboard adds an interactive
# merge tool on top of this for anything the rules miss.
# ---------------------------------------------------------------------------
ARTICLES = {'a', 'an', 'the', 'my', 'his', 'her', 'our'}
SYNONYMS = {
    'bicycle': 'bike',
    'television': 'tv',
    'automobile': 'car',
    'aeroplane': 'airplane',
    'plane': 'airplane',
    'puppy': 'dog',
    'kitty': 'cat',
    'kitten': 'cat',
    'sofa': 'couch',
}

def normalize_label(raw):
    s = (raw or '').strip().lower()
    s = re.sub(r"[^\w\s'-]", '', s)
    s = re.sub(r'\s+', ' ', s).strip()
    words = s.split(' ')
    while len(words) > 1 and words[0] in ARTICLES:
        words = words[1:]
    s = ' '.join(words)
    return SYNONYMS.get(s, s)


def decode_image(data_url):
    b64 = data_url.split(',', 1)[1] if ',' in data_url else data_url
    arr = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    return img


def thumb_b64(gray, max_side=140):
    h, w = gray.shape
    sc = max_side / max(h, w)
    small = cv2.resize(gray, (max(1, int(w * sc)), max(1, int(h * sc))))
    ok, buf = cv2.imencode('.png', small)
    return base64.b64encode(buf).decode('ascii')


def main(bundles_dir, out_path):
    files = sorted(glob.glob(os.path.join(bundles_dir, '*.json')))
    if not files:
        sys.exit(f'No bundle .json files found in {bundles_dir}')
    records, full = [], []
    for f in files:
        try:
            bundle = json.load(open(f))
        except Exception as e:
            print(f'  ! skipping {f}: {e}')
            continue
        student = bundle.get('student', os.path.basename(f))
        objs = bundle.get('objects', [])[:50]          # cap at 50 per student
        print(f'{student}: {len(objs)} objects')
        for obj in objs:
            gray = decode_image(obj['image'])
            if gray is None:
                continue
            res = analyze_drawing(gray)
            if res is None:
                print(f"  ! no contours for {obj.get('label')!r}, skipped")
                continue
            label = normalize_label(obj.get('label', ''))
            if not label:
                print('  ! empty label, skipped')
                continue
            rec = {
                'student': student,
                'label': label,
                'label_raw': obj.get('label_raw', obj.get('label', '')),
                'manmade': bool(obj.get('manmade')),
                'living': bool(obj.get('living')),
                'summary': {k: float(v) for k, v in res['summary'].items()},
                'vectors': res['vectors'],
                'n_contours': res['n_contours'],
                'thumb': thumb_b64(gray),
            }
            records.append(rec)
            full.append(res)

    if len(records) < 2:
        sys.exit('Need at least 2 processed drawings to build a dataset.')

    # ---- z-scores across the entire dataset (step 2C) ----
    tmp = [{'summary': r['summary']} for r in records]
    zscore_dataset(tmp)
    for r, t in zip(records, tmp):
        r['z'] = t['z']

    # ---- label frequency = number of distinct students per label ----
    by_label = {}
    for i, r in enumerate(records):
        by_label.setdefault(r['label'], []).append(i)
    freq = {lab: len({records[i]['student'] for i in idx})
            for lab, idx in by_label.items()}

    # ---- Step 2B examples: 2 most frequent labels x 3, 3 rarest ----
    ranked = sorted(freq, key=lambda l: (-freq[l], l))
    examples = {'frequent': [], 'rare': []}
    for lab in ranked[:2]:
        panels = []
        for i in by_label[lab][:3]:
            r = records[i]
            cat = f"{'manmade' if r['manmade'] else 'natural'} · " \
                  f"{'living' if r['living'] else 'non-living'}"
            panels.append({
                'student': r['student'], 'categories': cat,
                'panel': render_panel_b64(full[i], f"{lab} — {cat}"),
            })
        examples['frequent'].append({'label': lab, 'count': freq[lab],
                                     'panels': panels})
    rare_labels = [l for l in reversed(ranked) if freq[l] == freq[ranked[-1]]]
    used = 0
    for lab in rare_labels:
        if used >= 3:
            break
        i = by_label[lab][0]
        r = records[i]
        cat = f"{'manmade' if r['manmade'] else 'natural'} · " \
              f"{'living' if r['living'] else 'non-living'}"
        examples['rare'].append({'label': lab, 'count': freq[lab], 'panels': [{
            'student': r['student'], 'categories': cat,
            'panel': render_panel_b64(full[i], f"{lab} — {cat}"),
        }]})
        used += 1

    dataset = {
        'meta': {
            'generated': datetime.datetime.now().isoformat(timespec='seconds'),
            'n_students': len({r['student'] for r in records}),
            'n_drawings': len(records),
            'n_labels': len(freq),
        },
        'records': records,
        'examples': examples,
    }
    with open(out_path, 'w') as fh:
        json.dump(dataset, fh)
    print(f"\nWrote {out_path}: {dataset['meta']['n_drawings']} drawings, "
          f"{dataset['meta']['n_students']} students, "
          f"{dataset['meta']['n_labels']} unique labels "
          f"({os.path.getsize(out_path)//1024} KB)")


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
