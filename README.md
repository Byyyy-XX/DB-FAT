# DB-FAT

Dual-Branch Feature-Adaptive Transformer for movable-antenna channel reconstruction and P-aware pilot pattern design.

## Contents

- `models/fractal_dit.py`: DB-FAT network.
- `train.py`: training script.
- `selection.py`: P-aware pilot selection (rank-shift for P=1; stratified selection for P>=2), random masks, and cyclic pilot-slot assignment.
- `utils/config.py`: model and training configuration.

## Data input

This repository contains the model, training code, and selection logic. It does not include a channel generator or channel dataset. Provide an existing HDF5 file with a dataset named `channel`, shaped `[num_samples, 64, 128, 2, 4, 4]` (real/imaginary components in the third-from-last dimension).

## Install and train

```bash
pip install -r requirements.txt
python train.py --data /path/to/channel_data.h5
```

Default configuration: token dimension 256, 12 Transformer blocks, 8 attention heads, FFN dimension 1024, batch size 32, 100 epochs, AdamW, and a 20 dB training SNR.

## Selection logic

- Training initial probe: one randomly selected candidate per local region.
- Training mask: score-guided and uniform-random masks are mixed with equal probability.
- `P=1`: desynchronized rank-shift based on the predicted local score ranking.
- `P>=2`: divide each region's ranked candidates into `P` disjoint groups and randomly select one candidate from each group.
- The `T=8` pilot slots are assigned cyclically to the selected positions.

## Tests

```bash
python -m unittest discover -s tests -v
```

The training script expects externally prepared channel data. No numerical performance or exact reproduction claim is made by this code package alone.
