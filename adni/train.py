import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import GroupKFold
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm

from dataset import ADNIDataset, TABULAR_COLS
from model import ADNIClassifier

# ──────────────────────────────────────────
# 설정
# ──────────────────────────────────────────
TABULAR_PATH   = "./data/ADNI/tabular_merged.csv"
SAVE_DIR       = "./data/ADNI/checkpoints"
IMG_DIR        = "./data/ADNI/ADNI 3"

MODE           = 'fusion'   # 'fusion' | 'image' | 'tabular'
N_FOLDS        = 5
BATCH_SIZE     = 4
NUM_EPOCHS     = 50
FREEZE_EPOCHS  = 5          # 처음 N epoch은 backbone 고정
LR_FROZEN      = 1e-3       # Phase 1 lr
LR_UNFROZEN    = 1e-4       # Phase 2 lr
WEIGHT_DECAY   = 1e-2
DEVICE         = torch.device('cuda' if torch.cuda.is_available() else
                               'mps'  if torch.backends.mps.is_available() else 'cpu')

os.makedirs(SAVE_DIR, exist_ok=True)
print(f"[Config] Device: {DEVICE}, Mode: {MODE}")


# ──────────────────────────────────────────
# 클래스 가중치 계산 (불균형 대응)
# ──────────────────────────────────────────
def get_class_weights(labels, num_classes=3):
    counts = np.bincount(labels, minlength=num_classes)
    weights = 1.0 / (counts + 1e-6)
    weights = weights / weights.sum() * num_classes
    return torch.tensor(weights, dtype=torch.float32)


# ──────────────────────────────────────────
# 학습 1 epoch
# ──────────────────────────────────────────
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


# ──────────────────────────────────────────
# 평가
# ──────────────────────────────────────────
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in tqdm(loader, desc='Eval ', leave=False):
            image   = batch['image'].to(device)
            tabular = batch['tabular'].to(device)
            label   = batch['label'].to(device)

            output = model(image, tabular)
            loss   = criterion(output, label)

            total_loss += loss.item()
            preds       = output.argmax(1)
            correct    += (preds == label).sum().item()
            total      += label.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(label.cpu().numpy())

    return (total_loss / len(loader), correct / total,
            np.array(all_preds), np.array(all_labels))


# ──────────────────────────────────────────
# 메인 학습 루프 (GroupKFold)
# ──────────────────────────────────────────
def main():
    df = pd.read_csv(TABULAR_PATH)
    print(f"[Data] {len(df)}행, {df['PTID'].nunique()}명")
    print(f"[Data] DX 분포: {df['DX'].value_counts().to_dict()}")

    # GroupKFold: 피험자 단위 분할 (같은 사람이 train/test에 섞이지 않음)
    groups  = df['PTID'].values
    labels  = df['DX'].values
    gkf     = GroupKFold(n_splits=N_FOLDS)

    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(gkf.split(df, labels, groups)):
        print(f"\n{'='*50}")
        print(f"Fold {fold+1}/{N_FOLDS}")
        print(f"  Train: {len(train_idx)}행 ({len(set(groups[train_idx]))}명)")
        print(f"  Val:   {len(val_idx)}행 ({len(set(groups[val_idx]))}명)")

        # Dataset
        train_df = df.iloc[train_idx]
        val_df   = df.iloc[val_idx]

        # tabular 정규화 통계는 train 기준
        train_dataset = ADNIDataset(train_df, img_dir=IMG_DIR, augment=True)
        val_dataset   = ADNIDataset(val_df,   img_dir=IMG_DIR, augment=False)

        # val dataset에 train 통계 적용
        val_dataset.tab_mean = train_dataset.tab_mean
        val_dataset.tab_std  = train_dataset.tab_std

        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                                  shuffle=True,  num_workers=0, pin_memory=False)
        val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE,
                                  shuffle=False, num_workers=0, pin_memory=False)

        # 클래스 가중치
        train_labels  = train_df['DX'].values.astype(int)
        class_weights = get_class_weights(train_labels).to(DEVICE)
        criterion     = nn.CrossEntropyLoss(weight=class_weights)

        # 모델
        model = ADNIClassifier(mode=MODE).to(DEVICE)

        # ── Phase 1: backbone 고정 ──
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

            # Phase 2: backbone 해동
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

            print(f"  Epoch {epoch+1:2d}/{NUM_EPOCHS} | "
                  f"Train Loss: {train_loss:.4f} Acc: {train_acc:.3f} | "
                  f"Val Loss: {val_loss:.4f} Acc: {val_acc:.3f}")

            # 최고 성능 저장
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(model.state_dict(), best_path)

        # Fold 최종 평가
        model.load_state_dict(torch.load(best_path))
        _, final_acc, final_preds, final_true = evaluate(model, val_loader, criterion, DEVICE)

        print(f"\n  [Fold {fold+1}] Best Val Acc: {best_val_acc:.3f}")
        print(classification_report(final_true, final_preds,
                                    target_names=['CN', 'MCI', 'AD']))
        print("Confusion Matrix:")
        print(confusion_matrix(final_true, final_preds))

        fold_results.append(best_val_acc)

    print(f"\n{'='*50}")
    print(f"[결과] {N_FOLDS}-Fold 평균 Val Acc: {np.mean(fold_results):.3f} ± {np.std(fold_results):.3f}")
    for i, acc in enumerate(fold_results):
        print(f"  Fold {i+1}: {acc:.3f}")


if __name__ == '__main__':
    main()
