import torch
import os


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


PATCH_SIZE = (96, 96, 96)
BATCH_SIZE = 1
NUM_WORKERS = 2






GRAD_CHECKPOINT_DECODER = True



AUTO_FIT_PATCH = True
PATCH_CANDIDATES = [ (96, 96, 96), (64, 64, 64)]
GPU_MEM_HEADROOM = 0.90


DEEP_SUP_NATIVE_RES = True


EPOCHS_PRETRAIN = 350
EPOCHS_FINETUNE = 220





SKIP_PRETRAIN_IF_CKPT = True


LEARNING_RATE_PRETRAIN = 1e-4
LEARNING_RATE_FINETUNE = 5e-5
WARMUP_EPOCHS = 5





FULL_RES_HEAD = True




MODALITIES = ["T1C", "T1N", "T2F", "T2W"]


NORMALIZATION = "zscore"
CLIP_PERCENTILES = (0.5, 99.5)
BRAIN_CROP = True
CROP_MARGIN = 4




ADD_T1C_SUBTRACTION = True
IN_CHANNELS = len(MODALITIES) + int(ADD_T1C_SUBTRACTION)





USE_CACHE = True







CACHE_MIN_FREE_GB = 20


TRAIN_MIN_FREE_GB = 8




FREE_UNUSED_CACHE = True









RESUME = True

SKIP_NONFINITE_LOSS = True

MAX_CONSECUTIVE_NONFINITE = 20


FINAL_SWEEP_ON_VAL = True
FINAL_EVAL_ON_TEST = True




FG_SAMPLE_PROB = 0.75



CLASS_SAMPLE_WEIGHTS = {1: 0.3, 2: 0.2, 3: 0.5}






LOSS_W_CE          = 0.3
LOSS_W_REGION_DICE = 1.0
LOSS_W_REGION_BCE  = 0.5
REGION_WEIGHTS     = (1.0, 1.0, 2.0)
DEEP_SUP_WEIGHTS   = (0.4, 0.2)


RUN2_CE_CLASS_WEIGHTS = (0.5, 1.0, 1.0, 3.0)
RUN2_ET_TVERSKY_WEIGHT = 0.30
RUN2_TVERSKY_ALPHA = 0.35
RUN2_TVERSKY_BETA = 0.65
WEIGHT_DECAY = 0.01
EMA_DECAY = 0.995







DECODE_MODE = "regions"
T_WT, T_TC, T_ET = 0.5, 0.5, 0.5
USE_POSTPROC      = True
MIN_COMPONENT_VOX = 50
ET_MIN_COMPONENT_VOX = 50
ET_MIN_VOXELS     = 100
FILL_HOLES        = True


VAL_INTERVAL      = 1
VAL_OVERLAP       = 0.5
VAL_TTA           = False
VAL_HD95          = True


SW_OVERLAP        = 0.7
SW_MODE           = "gaussian"
USE_TTA           = True

TTA_FLIP_AXES     = [(2,), (3,), (4,), (2, 3), (2, 4), (3, 4), (2, 3, 4)]





_HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.environ.get("JOURNAL_BASE") or os.path.abspath(os.path.join(_HERE, *(('..', '..'))))
CACHE_DIR = os.path.join(BASE_DIR, "cache")


MODEL_ROOT = os.path.join(BASE_DIR, "model")
REPORT_ROOT = os.path.join(BASE_DIR, "report")
LOG_DIR = os.path.join(BASE_DIR, "logs")
MODEL_DIR = MODEL_ROOT

_DS = os.path.join(BASE_DIR, "dataset_split")
BRATS2023_TRAIN = os.path.join(_DS, "BraTS2023", "train")
BRATS2023_VAL = os.path.join(_DS, "BraTS2023", "val")
BRATS2024_TRAIN = os.path.join(_DS, "BraTS2024", "train")
BRATS2024_VAL = os.path.join(_DS, "BraTS2024", "val")


BRATS2023_TEST = os.path.join(_DS, "BraTS2023", "test")


def pretrain_ckpt():
    return os.path.join(MODEL_ROOT, "pretrain", "swinunetr_cbam_best.pth")


def phase_complete(phase):
    d = os.path.join(MODEL_ROOT, phase)
    if os.path.exists(os.path.join(d, "TRAINING_COMPLETE.json")):
        return True
    return (os.path.exists(os.path.join(d, "swinunetr_cbam_best.pth"))
            and not os.path.exists(os.path.join(d, "resume_state.pth")))


def preprocessing_settings(old_model=False):
    if old_model:
        return {"mods": MODALITIES, "norm": "minmax", "clip": None,
                "crop": False, "margin": 0, "sub": False}
    return {"mods": MODALITIES, "norm": NORMALIZATION, "clip": list(CLIP_PERCENTILES),
            "crop": BRAIN_CROP, "margin": CROP_MARGIN, "sub": ADD_T1C_SUBTRACTION}
