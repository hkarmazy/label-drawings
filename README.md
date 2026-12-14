# Label Drawings Class Demo Kit — Ontological Categories × Visual Properties

**Use it online:** https://hkarmazy.github.io/label-drawings/
(student app, teacher dashboard, and a demo dashboard with simulated data).

`class_data/` holds an anonymized real class dataset (19 students, 76 drawings):
student names were replaced with `Student 01`–`Student 19`. Load
`class_data/dataset.json` in `teacher_dashboard.html`, or re-run
`python process_bundles.py class_data/bundles dataset.json`.

Three pieces, one workflow. Students collect and label drawings at home; the
analysis runs once on the collected files; the dashboard is what you project
in class.

## The workflow (across days)

**Day(s) before class — students, at home**
1. Send each student `student_app.html` (any browser, no install).
2. They upload their scanned forms (PDF/PNG/JPEG). The app splits each page
   into its 4 boxes, they adjust the blue crop box if needed, type the
   **English label** for each drawing, and pick its two categories
   (man-made/natural, living/non-living). Up to 50 objects.
3. They click **Export bundle file** and submit the downloaded
   `bundle_<name>.json` to you (Canvas/email/Dropbox).

**Before class — you (or Claude in Cowork)**
4. Put all bundle files in one folder, then run:
   ```
   pip install numpy scipy opencv-python scikit-image matplotlib
   python process_bundles.py <bundles_folder> dataset.json
   ```
   (~0.2 s per drawing; a full class takes under 5 minutes.)

**In class — you**
5. Open `teacher_dashboard.html` in a browser and load `dataset.json`.
   Walk the three tabs: Step 1 labels → Step 2 visual properties →
   Step 3 the link.

`teacher_dashboard_DEMO.html` is the same dashboard with a simulated
20-student dataset already embedded (built from the four real example
drawings, perturbed; label variants exercise the normalization) — open it to
rehearse the class discussion without any data collection.

## What the analysis computes

Per drawing, following the Bernhardt-Walther Mid-Level Vision Toolbox
(MLV / pyMLV; missing Python pieces ported from the MATLAB sources):

- background masking → contour extraction → vectorized line drawing
- **medial-axis mirror symmetry** (MAT branch straightness, smoothed, ^10)
- **local curvature** (orientation change per unit length, log-binned 0–90°)
- **contour length** (log-binned)
- **edge orientation** (8 bins over 180°; cardinal proportion = horizontal +
  vertical bins summed)

Each property → an 8-bin vector normalized to proportions of the total
contour length. Per-drawing averages (+ cardinal proportion) are z-scored
across the entire class dataset (Step 2C) and split by the ontological
categories (Step 3).

## Label normalization

Applied twice, deliberately:
- **In the student app and again in `process_bundles.py`:** lowercase, trim,
  strip punctuation, drop leading articles ("a ball" → "ball"), plus a small
  synonym map (bicycle→bike, puppy→dog, …) you can edit at the top of
  `process_bundles.py`.
- **In the dashboard (Step 1):** an interactive merge tool — click two or
  more label chips that mean the same object, hit **Merge selected**;
  every graph updates immediately. **Reset all merges** undoes it.

## Files

| file | role |
|---|---|
| `student_app.html` | student collection app (single file, no server) |
| `process_bundles.py` | bundles → analysis → `dataset.json` |
| `mlv_pipeline.py` | the visual-property computation (imported by the above) |
| `render_panel.py` | per-drawing analysis panel figures (imported by the above) |
| `teacher_dashboard.html` | classroom dashboard (load `dataset.json`) |
| `teacher_dashboard_DEMO.html` | dashboard with simulated class embedded |
| `make_demo_bundles.py` | regenerates the simulated bundles if wanted |
| `dataset_demo.json`, `demo_bundles.zip` | simulated class data |
| `class_data/` | anonymized real class bundles + processed `dataset.json` |
| `Drawing_Activity_Walkthrough.pptx` | student-facing walkthrough slides |
| `example_student_form.png` | example of a completed drawing form |

## Notes & knobs

- Quadrant geometry assumes the standard form (2×2 boxes, label strip at the
  bottom of each box). Students can fix any bad auto-crop by dragging the box.
- Drawings should be dark pen/pencil on white paper; the threshold is
  adaptive, but faint pencil scans benefit from scanner contrast.
- The processing script skips drawings with no detectable contours and
  reports them, so one bad scan never blocks the class dataset.
- Frequency in Step 1 counts **distinct students per label** (not drawings).

## References

- Walther, D. B., Farzanfar, D., Han, S., & Rezanejad, M. (2023). The mid-level vision toolbox for computing structural properties of real-world images. *Frontiers in Computer Science*. https://doi.org/10.3389/fcomp.2023.1140723
- Brody, G., & Csibra, G. (2025). Discourse referents in infancy. *Psychological Review*. https://doi.org/10.1037/rev0000545
