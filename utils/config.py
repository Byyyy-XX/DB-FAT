from pathlib import Path
import torch


class Config:
    # System dimensions
    M = 64
    K = 128
    N_X = 4
    N_Y = 4
    LOCAL_CANDIDATES = N_X * N_Y

    # DB-FAT architecture (paper/rebuttal configuration)
    HIDDEN_DIM = 256
    DEPTH = 12
    NUM_HEADS = 8

    # Training configuration
    BATCH_SIZE = 32
    EPOCHS = 100
    LR = 1e-4
    WEIGHT_DECAY = 1e-4
    SCHEDULER_STEP = 30
    SCHEDULER_GAMMA = 0.5
    TRAIN_SNR_DB = 20.0
    SCORE_LOSS_WEIGHT = 0.1
    RANDOM_MASK_PROB = 0.5
    PILOT_SLOTS = 8

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
