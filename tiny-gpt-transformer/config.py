import torch

DATA_PATH = "data/input.txt"
MODEL_PATH = "tiny_gpt.pt"

BLOCK_SIZE = 128
BATCH_SIZE = 64
EMBED_DIM = 128
NUM_HEADS = 4
FF_DIM = 512
NUM_LAYERS = 4
DROPOUT = 0.1

STEPS = 5000
LR = 3e-4
EVAL_EVERY = 500
SEED = 42

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
