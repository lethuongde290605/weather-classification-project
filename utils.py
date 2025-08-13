import os
import random
import shutil
from typing import Dict, Tuple, List, Optional
from tqdm import tqdm
import torch
import numpy as np
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".webp"}

def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def is_image_file(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in IMG_EXTS

def split_dataset_by_folder(raw_root: str, out_root: str,
                            splits: Tuple[float, float, float] = (0.7, 0.15, 0.15),
                            seed: int = 42,
                            copy: bool = True):
    """Split a folder dataset into train/val/test by class subfolders.
    raw_root/
        classA/*.jpg
        classB/*.jpg
    out_root/
        train/classA/*.jpg
        val/classA/*.jpg
        test/classA/*.jpg
    """
    assert abs(sum(splits) - 1.0) < 1e-6, "Splits must sum to 1.0"
    train_ratio, val_ratio, test_ratio = splits
    rng = random.Random(seed)

    for split in ["train", "val", "test"]:
        ensure_dir(os.path.join(out_root, split))

    classes = sorted([d for d in os.listdir(raw_root) if os.path.isdir(os.path.join(raw_root, d))])
    for cls in classes:
        src_dir = os.path.join(raw_root, cls)
        images = [f for f in os.listdir(src_dir) if is_image_file(f)]
        images.sort()
        rng.shuffle(images)
        n = len(images)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        n_test = n - n_train - n_val
        splits_idx = {
            "train": images[:n_train],
            "val": images[n_train:n_train+n_val],
            "test": images[n_train+n_val:],
        }
        for split, files in splits_idx.items():
            dst_dir = os.path.join(out_root, split, cls)
            ensure_dir(dst_dir)
            for fname in tqdm(files, desc=f"Copy {cls} -> {split}", leave=False):
                src = os.path.join(src_dir, fname)
                dst = os.path.join(dst_dir, fname)
                if copy:
                    shutil.copy2(src, dst)
                else:
                    # Hard-link if possible (saves space); fallback to copy.
                    try:
                        os.link(src, dst)
                    except Exception:
                        shutil.copy2(src, dst)

def compute_classification_metrics(y_true: List[int], y_pred: List[int], labels: List[str]) -> Dict:
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, average=None, labels=range(len(labels)), zero_division=0)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    micro_p, micro_r, micro_f1, _ = precision_recall_fscore_support(y_true, y_pred, average="micro", zero_division=0)
    return {
        "accuracy": acc,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "micro_precision": micro_p,
        "micro_recall": micro_r,
        "micro_f1": micro_f1,
        "per_class": {
            label: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]), "support": int(support[i])}
            for i, label in enumerate(labels)
        }
    }

def plot_confusion(y_true: List[int], y_pred: List[int], labels: List[str], save_path: str) -> str:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    fig, ax = plt.subplots(figsize=(8, 8))
    im = ax.imshow(cm, interpolation='nearest')
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=range(len(labels)),
           yticks=range(len(labels)),
           xticklabels=labels, yticklabels=labels,
           ylabel='True label',
           xlabel='Predicted label',
           title='Confusion Matrix')
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    # Annotate cells
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center")
    fig.tight_layout()
    ensure_dir(os.path.dirname(save_path))
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path

def save_checkpoint(save_path: str, model, optimizer=None, scheduler=None, epoch: int = 0,
                    val_loss: Optional[float] = None, val_acc: Optional[float] = None,
                    class_to_idx: Optional[Dict[str, int]] = None):
    state = {
        "model_state": model.state_dict(),
        "epoch": epoch,
        "val_loss": val_loss,
        "val_acc": val_acc,
    }
    if optimizer is not None:
        state["optim_state"] = optimizer.state_dict()
    if scheduler is not None:
        state["sched_state"] = scheduler.state_dict()
    if class_to_idx is not None:
        state["class_to_idx"] = class_to_idx
    ensure_dir(os.path.dirname(save_path))
    torch.save(state, save_path)

def load_checkpoint(load_path: str, model, optimizer=None, scheduler=None, map_location=None):
    ckpt = torch.load(load_path, map_location=map_location)
    model.load_state_dict(ckpt["model_state"])  # strict=True by default
    if optimizer is not None and "optim_state" in ckpt:
        optimizer.load_state_dict(ckpt["optim_state"])
    if scheduler is not None and "sched_state" in ckpt:
        scheduler.load_state_dict(ckpt["sched_state"])
    extra = {k: ckpt.get(k) for k in ["epoch", "val_loss", "val_acc", "class_to_idx"]}
    return extra
