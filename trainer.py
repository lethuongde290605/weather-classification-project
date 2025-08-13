from typing import Optional, Dict, Any
import os
from tqdm import tqdm
import torch
from torch.utils.data import DataLoader
from utils import compute_classification_metrics, plot_confusion, save_checkpoint, ensure_dir
from torch.cuda.amp import autocast, GradScaler

class Trainer:
    def __init__(self, model, criterion, optimizer, scheduler=None,
                 device=None, save_dir: str = "checkpoints",
                 save_every: int = 1, mixed_precision: bool = True):
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        self.save_dir = save_dir
        self.save_every = save_every
        self.scaler = GradScaler(enabled=(mixed_precision and self.device.type == "cuda"))
        ensure_dir(self.save_dir)

    def _step_batch(self, batch, train: bool = True):
        images = batch["images"].to(self.device, non_blocking=True)
        labels_idx = batch["labels_idx"].to(self.device, non_blocking=True)
        labels_onehot = batch["labels_onehot"].to(self.device, non_blocking=True)
        self.optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=(self.scaler.is_enabled())):
            logits = self.model(images)
            loss = self.criterion(logits, targets_onehot=labels_onehot, targets_idx=labels_idx)
        if train:
            if self.scaler.is_enabled():
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                self.optimizer.step()
        return loss.item(), logits.detach(), labels_idx.detach()

    def fit(self, train_loader: DataLoader, val_loader: Optional[DataLoader],
            epochs: int, class_names, class_to_idx: Dict[str, int]) -> Dict[str, Any]:
        best_val = float("inf")
        best_path = None
        history = {"train_loss": [], "val_loss": []}
        for epoch in range(1, epochs + 1):
            # Train
            self.model.train()
            pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [train]")
            running_loss = 0.0
            for batch in pbar:
                loss, _, _ = self._step_batch(batch, train=True)
                running_loss += loss
                pbar.set_postfix({"loss": f"{loss:.4f}"})
            train_loss = running_loss / max(1, len(train_loader))
            history["train_loss"].append(train_loss)

            # Validate
            val_loss = None
            if val_loader is not None:
                self.model.eval()
                val_running = 0.0
                all_preds = []
                all_labels = []
                with torch.no_grad():
                    for batch in tqdm(val_loader, desc=f"Epoch {epoch}/{epochs} [val]"):
                        loss, logits, labels_idx = self._step_batch(batch, train=False)
                        val_running += loss
                        all_preds.extend(logits.argmax(dim=1).cpu().tolist())
                        all_labels.extend(labels_idx.cpu().tolist())
                val_loss = val_running / max(1, len(val_loader))
                history["val_loss"].append(val_loss)
                metrics = compute_classification_metrics(all_labels, all_preds, class_names)
                # Save checkpoint if improved
                if val_loss < best_val:
                    best_val = val_loss
                    best_path = os.path.join(self.save_dir, "best.ckpt.pt")
                    save_checkpoint(best_path, self.model, self.optimizer, self.scheduler, epoch, val_loss, metrics.get("accuracy"), class_to_idx)
            # Step scheduler
            if self.scheduler is not None:
                self.scheduler.step()
            # Save periodic checkpoint
            if (epoch % self.save_every) == 0:
                save_checkpoint(os.path.join(self.save_dir, f"epoch_{epoch}.pt"), self.model, self.optimizer, self.scheduler, epoch, val_loss, None, class_to_idx)
        return {"history": history, "best_ckpt": best_path, "best_val": best_val}

    def evaluate(self, loader: DataLoader, class_names, save_cm_path: Optional[str] = None) -> Dict[str, Any]:
        self.model.eval()
        all_preds = []
        all_labels = []
        running = 0.0
        with torch.no_grad():
            for batch in tqdm(loader, desc="Evaluate"):
                loss, logits, labels_idx = self._step_batch(batch, train=False)
                running += loss
                all_preds.extend(logits.argmax(dim=1).cpu().tolist())
                all_labels.extend(labels_idx.cpu().tolist())
        avg_loss = running / max(1, len(loader))
        metrics = compute_classification_metrics(all_labels, all_preds, class_names)
        if save_cm_path is not None:
            plot_confusion(all_labels, all_preds, class_names, save_cm_path)
            metrics["confusion_matrix_path"] = save_cm_path
        metrics["loss"] = avg_loss
        return metrics
