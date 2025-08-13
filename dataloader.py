import os
from typing import Optional, Tuple, Dict, Any
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import torch.nn.functional as F

class DataCollator:
    """Collate samples from ImageFolder into a batch dict with one-hot labels."""
    def __init__(self, num_classes: int):
        self.num_classes = num_classes

    def __call__(self, batch):
        # batch is a list of (image_tensor, class_idx)
        images, labels_idx = zip(*batch)
        images = torch.stack(images, dim=0)
        labels_idx = torch.tensor(labels_idx, dtype=torch.long)
        labels_onehot = F.one_hot(labels_idx, num_classes=self.num_classes).float()
        return {
            "images": images,
            "labels_idx": labels_idx,
            "labels_onehot": labels_onehot,
        }

def build_transforms(image_size: int = 224, augment: bool = True):
    if augment:
        train_tfms = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
    else:
        train_tfms = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
    eval_tfms = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    return train_tfms, eval_tfms

def build_dataloaders(processed_data_dir: str,
                      batch_size: int = 32,
                      num_workers: int = 2,
                      image_size: int = 224,
                      augment: bool = True,
                      seed: int = 42) -> Tuple[DataLoader, Optional[DataLoader], DataLoader, Dict[str, Any]]:
    """Create train/val/test DataLoaders from a processed directory with subfolders.
    processed_data_dir/
        train/<class_name>/*.jpg
        val/<class_name>/*.jpg
        test/<class_name>/*.jpg
    Returns loaders and meta containing mappings and num_classes.
    """
    train_tfms, eval_tfms = build_transforms(image_size=image_size, augment=augment)

    splits = {}
    for split in ["train", "val", "test"]:
        split_dir = os.path.join(processed_data_dir, split)
        if os.path.isdir(split_dir) and len(os.listdir(split_dir)) > 0:
            tfms = train_tfms if split == "train" else eval_tfms
            splits[split] = datasets.ImageFolder(split_dir, transform=tfms)
        else:
            splits[split] = None

    # Determine classes from the available split (prefer train)
    ref_ds = splits.get("train") or splits.get("val") or splits.get("test")
    if ref_ds is None:
        raise FileNotFoundError(f"No split directories found under {processed_data_dir}. Expected train/ val/ test/ with class subfolders.")

    class_to_idx = ref_ds.class_to_idx
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    num_classes = len(class_to_idx)

    collator = DataCollator(num_classes=num_classes)

    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = None
    val_loader = None
    test_loader = None

    if splits["train"] is not None:
        train_loader = DataLoader(splits["train"], batch_size=batch_size, shuffle=True,
                                  num_workers=num_workers, pin_memory=True, collate_fn=collator, generator=g)
    if splits["val"] is not None:
        val_loader = DataLoader(splits["val"], batch_size=batch_size, shuffle=False,
                                num_workers=num_workers, pin_memory=True, collate_fn=collator)
    if splits["test"] is not None:
        test_loader = DataLoader(splits["test"], batch_size=batch_size, shuffle=False,
                                 num_workers=num_workers, pin_memory=True, collate_fn=collator)

    meta = {
        "class_to_idx": class_to_idx,
        "idx_to_class": idx_to_class,
        "num_classes": num_classes,
    }
    return train_loader, val_loader, test_loader, meta
