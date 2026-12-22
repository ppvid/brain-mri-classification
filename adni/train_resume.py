import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import GroupKFold
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm

sys.path.insert(0, './data/ADNI/MedicalNet')
sys.path.insert(0, './data/ADNI')

from dataset import ADNIDataset, TABULAR_COLS
from model import ADNIClassifier

# ──────────────────────────────────────────
# 설정
# ──────────────────────────────────────────
TABULAR_PATH  = "./data/adni/tabular_merged_1Y.csv"
SAVE_DIR      = "./data/ADNI/checkpoints"
IMG_DIR       = "./data/ADNI/ADNI 3"
LOG_PATH      = "./data/ADNI/train_log.txt"

RESUME_FROM   = 4        # ← fold 4부터 시작
MODE          = 'fusion'
N_FOLDS       = 5
BATCH_SIZE    = 4
NUM_EPOCHS    = 50
FREEZE_EPOCHS = 5
LR_FROZEN     = 1e-3
LR_UNFROZEN   = 1e-4
WEIGHT_DECAY  = 1e-2
DEVICE        = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

os.makedirs(SAVE_DIR, exist_ok=True)


def log(msg):
    print(msg)
    with open(LOG_PATH, 'a') as f:
        f.write(msg + '\n')


def get_class_weights(labels, num_classes=3):
    counts  = np.bincount(labels, minlength=num_classes)
    weights = 1.0 / (counts + 1e-6)
    weights = weights / weights.sum() * num_classes
    return torch.tensor(weights, dtype=torch.float32)


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for batch in tqdm(loader, desc='Train', leave=False):
        image   = batch['image'].to(device)
        tabular = batch['tabular'].to(device)
        label   = batch['label'].to(device)
        optimizer.zero_grad()
        output = model(image, tabular)
        loss   = criterion(output, label)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        correct    += (output.argmax(1) == label).sum().item()
        total      += label.size(0)
    return total_loss / len(loader), correct / total


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc='Eval ', leave=False):
            image   = batch['image'].to(device)
            tabular = batch['tabular'].to(device)
            label   = batch['label'].to(device)
            output  = model(image, tabular)
            loss    = criterion(output, label)
            total_loss += loss.item()
            preds       = output.argmax(1)
            correct    += (preds == label).sum().item()
            total      += label.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(label.cpu().numpy())
    return total_loss / len(loader), correct / total, np.array(all_preds), np.array(all_labels)


def main():
    df     = pd.read_csv(TABULAR_PATH)
    groups = df['Subject'].values
    labels = df['DX_label'].values
    gkf    = GroupKFold(n_splits=N_FOLDS)

    log(f'\n[Resume] Fold {RESUME_FROM}부터 시작 | Device: {DEVICE}')

    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(gkf.split(df, labels, groups)):
        if fold + 1 < RESUME_FROM:
            continue

        log(f"\n{'='*50}")
        log(f"Fold {fold+1}/{N_FOLDS}")
        log(f"  Train: {len(train_idx)}행 ({len(set(groups[train_idx]))}명)")
        log(f"  Val:   {len(val_idx)}행 ({len(set(groups[val_idx]))}명)")

        train_df = df.iloc[train_idx]
        val_df   = df.iloc[val_idx]

        train_dataset = ADNIDataset(train_df, img_dir=IMG_DIR, augment=True)
        val_dataset   = ADNIDataset(val_df,   img_dir=IMG_DIR, augment=False)
        val_dataset.tab_mean = train_dataset.tab_mean
        val_dataset.tab_std  = train_dataset.tab_std

        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                                  shuffle=True,  num_workers=0, pin_memory=False,
                                  drop_last=True)
        val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE,
                                  shuffle=False, num_workers=0, pin_memory=False)

        train_labels  = train_df['DX_label'].values.astype(int)
        class_weights = get_class_weights(train_labels).to(DEVICE)
        criterion     = nn.CrossEntropyLoss(weight=class_weights)

        model = ADNIClassifier(mode=MODE).to(DEVICE)
        model.freeze_backbone()
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=LR_FROZEN, weight_decay=WEIGHT_DECAY
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=NUM_EPOCHS - FREEZE_EPOCHS
        )

        best_val_acc = 0
        best_path    = os.path.join(SAVE_DIR, f'best_fold{fold+1}.pth')

        for epoch in range(NUM_EPOCHS):
            if epoch == FREEZE_EPOCHS:
                model.unfreeze_backbone()
                optimizer = torch.optim.AdamW(
                    model.parameters(), lr=LR_UNFROZEN, weight_decay=WEIGHT_DECAY
                )
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=NUM_EPOCHS - FREEZE_EPOCHS
                )

            train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, DEVICE)
            val_loss, val_acc, preds, true = evaluate(model, val_loader, criterion, DEVICE)

            if epoch >= FREEZE_EPOCHS:
                scheduler.step()

            msg = (f"  Epoch {epoch+1:2d}/{NUM_EPOCHS} | "
                   f"Train Loss: {train_loss:.4f} Acc: {train_acc:.3f} | "
                   f"Val Loss: {val_loss:.4f} Acc: {val_acc:.3f}")
            log(msg)

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(model.state_dict(), best_path)

        model.load_state_dict(torch.load(best_path, map_location=DEVICE, weights_only=False))
        _, final_acc, final_preds, final_true = evaluate(model, val_loader, criterion, DEVICE)

        log(f"\n  [Fold {fold+1}] Best Val Acc: {best_val_acc:.3f}")
        report = classification_report(final_true, final_preds, target_names=['CN', 'MCI', 'AD'])
        log(report)
        log("Confusion Matrix:")
        log(str(confusion_matrix(final_true, final_preds)))

        fold_results.append(best_val_acc)

    log(f"\n{'='*50}")
    log(f"[Fold 4~5 결과] 평균 Val Acc: {np.mean(fold_results):.3f} ± {np.std(fold_results):.3f}")


if __name__ == '__main__':
    main()
