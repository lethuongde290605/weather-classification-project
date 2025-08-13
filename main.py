import os
import argparse
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from dataloader import build_dataloaders
from model import create_model
from loss import CrossEntropyFromOneHot
from trainer import Trainer
from utils import seed_everything, get_device, split_dataset_by_folder, ensure_dir

def parse_args():
    parser = argparse.ArgumentParser(description="Weather Classification Training")
    parser.add_argument("--raw_data_dir", type=str, default="data/raw", help="Path to RAW dataset (11 class folders)." )
    parser.add_argument("--processed_data_dir", type=str, default="data/processed", help="Where to create train/val/test splits." )
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--model_name", type=str, default="resnet18", choices=["resnet18", "simple_cnn"])
    parser.add_argument("--pretrained", type=lambda x: x.lower() in ["1","true","yes"], default=True)
    parser.add_argument("--augment", type=lambda x: x.lower() in ["1","true","yes"], default=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_dir", type=str, default="checkpoints")
    parser.add_argument("--save_every", type=int, default=1, help="Save checkpoint every N epochs.")
    parser.add_argument("--label_smoothing", type=float, default=0.0)
    parser.add_argument("--force_split", action="store_true", help="Force re-splitting even if processed dir exists.")
    return parser.parse_args()

def main():
    args = parse_args()
    seed_everything(args.seed)
    device = get_device()
    print(f"Using device: {device}")

    # Step 1: Split raw dataset into train/val/test if needed
    train_dir = os.path.join(args.processed_data_dir, "train")
    need_split = args.force_split or (not os.path.isdir(train_dir) or len(os.listdir(train_dir)) == 0)
    if need_split:
        print("[Split] Creating train/val/test (70/15/15) from raw dataset...")
        split_dataset_by_folder(args.raw_data_dir, args.processed_data_dir, splits=(0.7, 0.15, 0.15), seed=args.seed, copy=True)
    else:
        print("[Split] Found existing processed dataset. Skipping.")

    # Step 2: Build dataloaders
    train_loader, val_loader, test_loader, meta = build_dataloaders(
        processed_data_dir=args.processed_data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=args.image_size,
        augment=args.augment,
        seed=args.seed
    )
    class_to_idx = meta["class_to_idx"]
    idx_to_class = meta["idx_to_class"]
    class_names = [idx_to_class[i] for i in range(len(idx_to_class))]
    num_classes = meta["num_classes"]
    print(f"Classes ({num_classes}): {class_names}")

    # Step 3: Model, Loss, Optimizer, Scheduler
    model = create_model(args.model_name, num_classes=num_classes, pretrained=args.pretrained).to(device)
    criterion = CrossEntropyFromOneHot(label_smoothing=args.label_smoothing)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Step 4: Trainer
    trainer = Trainer(model, criterion, optimizer, scheduler, device=device, save_dir=args.save_dir, save_every=args.save_every, mixed_precision=True)
    history = trainer.fit(train_loader, val_loader, epochs=args.epochs, class_names=class_names, class_to_idx=class_to_idx)
    print("Training finished. Best checkpoint:", history.get("best_ckpt"), "val loss:", history.get("best_val"))

    # Step 5: Evaluate on test set
    if test_loader is not None:
        ensure_dir("outputs")
        metrics = trainer.evaluate(test_loader, class_names, save_cm_path=os.path.join("outputs", "confusion_matrix.png"))
        print("Test metrics:", metrics)
    else:
        print("No test set found.")

if __name__ == "__main__":
    main()
