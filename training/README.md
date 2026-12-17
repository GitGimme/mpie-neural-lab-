# MPIE Neural Engine — baseline v0.1

This directory contains the first real trainable segmentation model. The
public neural-network animation on the site is a visualization; this code is
the actual model implementation.

## Model task

A compact U-Net predicts four pixel classes:

| ID | Class | Meaning |
|---:|---|---|
| 0 | Background | Outside panel artwork |
| 1 | Panel | Panel artwork |
| 2 | Dialogue | Text/dialogue region, explicitly protected |
| 3 | Gutter | Visible space or separator between panels |

Dialogue is labeled separately so evaluation can measure whether a predicted
separator intrudes into dialogue. The model does not yet solve every
continuous-art or cross-panel composition case; those require representative
annotations and later instance-level refinement.

## Dataset layout

Keep source scans unchanged. For each image, create a single-channel PNG mask
with the same filename stem:

```
dataset/
  images/
    train/
    val/
  masks/
    train/
    val/
```

Mask pixel values must be exactly 0, 1, 2, or 3 as defined above. Do not train
on blank masks, guessed labels, or unreviewed automatic splitter output.

For the first experiment, manually label a small, varied set of panels:
ordinary gutters, borderless transitions, dialogue near edges, continuous
artwork, and fragment-like compositions. Keep validation images separate
from training images.

## Colab training

From the repository root:

```bash
python training/train.py --data dataset --out checkpoints --epochs 25 --size 512
```

The script writes `checkpoints/best.pt`, `checkpoints/last.pt`, and
`checkpoints/history.json`.

## Current limitations

- This is a baseline semantic segmenter, not a finished panel-instance model.
- A small dataset will overfit; validation loss alone is not a quality claim.
- A later evaluation stage must measure boundary precision/recall, dialogue
  intrusion, fragment rate, duplicate rate, source coverage, and abstention.
- Do not connect predictions to destructive file operations. All previews
  should be written to a separate output directory.
