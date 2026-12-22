import sys
import numpy as np
import pandas as pd
import torch
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold

sys.path.insert(0, './data/ADNI/MedicalNet')
sys.path.insert(0, './data/ADNI')

from dataset import ADNIDataset, TABULAR_COLS, preprocess_df
from model import ADNIClassifier

TABULAR_PATH = './data/adni/tabular_merged_1Y.csv'
IMG_DIR      = './data/ADNI/ADNI 3'
CKPT_DIR     = './data/ADNI/checkpoints'
OUT_DIR      = './data/ADNI'
DEVICE       = torch.device('cpu')

FEATURE_NAMES_KR = [
    '해마 부피', '편도체 부피', '내후각피질 부피', '측뇌실 부피', '중간측두엽 부피', '전체뇌 부피',
    '나이', '성별', '교육연수', 'APOE ε4',
    'CDR-SB', 'MMSE', 'ADAS-13', 'FAQ', '우울척도(GDS)',
    '논리기억 지연', '논리기억 즉각', 'RAVLT 즉각', 'RAVLT 학습', 'Trail Making B'
]

def main():
    df     = pd.read_csv(TABULAR_PATH)
    groups = df['Subject'].values
    labels = df['DX_label'].values
    gkf    = GroupKFold(n_splits=5)

    all_shap = []  # (N, 20, 3)
    all_tabs = []  # (N, 20)

    for fold, (train_idx, val_idx) in enumerate(gkf.split(df, labels, groups)):
        ckpt = f'{CKPT_DIR}/best_fold{fold+1}.pth'
        print(f'\nFold {fold+1} SHAP 계산 중...')

        train_df = df.iloc[train_idx]
        val_df   = df.iloc[val_idx]

        # 전처리 + 정규화
        train_ds = ADNIDataset(train_df, img_dir=IMG_DIR, augment=False)
        val_ds   = ADNIDataset(val_df,   img_dir=IMG_DIR, augment=False)
        val_ds.tab_mean = train_ds.tab_mean
        val_ds.tab_std  = train_ds.tab_std

        train_tab = np.stack([train_ds[i]['tabular'].numpy() for i in range(len(train_ds))])
        val_tab   = np.stack([val_ds[i]['tabular'].numpy()   for i in range(len(val_ds))])

        # 모델 — tabular encoder + classifier만 사용 (이미지 인코더 제외)
        model = ADNIClassifier(mode='tabular').to(DEVICE)  # ★ tabular only
        # fusion 체크포인트에서 tabular 관련 가중치만 로드
        state = torch.load(ckpt, map_location=DEVICE, weights_only=False)
        tab_state = {k: v for k, v in state.items() if 'tab_encoder' in k or 'classifier' in k}
        model.load_state_dict(tab_state, strict=False)
        model.eval()

        # predict 함수 — tabular only, 배치 작게
        def predict(tab_np):
            results = []
            for i in range(0, len(tab_np), 16):
                batch = torch.tensor(tab_np[i:i+16], dtype=torch.float32)
                dummy_img = torch.zeros(len(batch), 1, 96, 114, 96)
                with torch.no_grad():
                    out  = model(dummy_img, batch)
                    prob = torch.softmax(out, dim=1).numpy()
                results.append(prob)
            return np.concatenate(results, axis=0)

        # 배경 샘플 30개로 줄임
        bg = shap.sample(train_tab, min(30, len(train_tab)))
        explainer   = shap.KernelExplainer(predict, bg)
        shap_values = explainer.shap_values(val_tab, nsamples=50)
        # list of 3 arrays (N_val, 20)

        shap_3d = np.stack(shap_values, axis=2)  # (N_val, 20, 3)
        all_shap.append(shap_3d)
        all_tabs.append(val_tab)
        print(f'Fold {fold+1} 완료')

    all_shap = np.concatenate(all_shap, axis=0)  # (N_total, 20, 3)
    all_tabs = np.concatenate(all_tabs, axis=0)  # (N_total, 20)

    class_names = ['CN', 'MCI', 'AD']
    colors      = ['#2196F3', '#FF9800', '#F44336']

    # ── 1. 클래스별 피처 중요도 ──
    fig, axes = plt.subplots(1, 3, figsize=(18, 7))
    for cls_idx, (cls_name, color) in enumerate(zip(class_names, colors)):
        mean_abs     = np.abs(all_shap[:, :, cls_idx]).mean(axis=0)
        order        = np.argsort(mean_abs)
        names_sorted = [FEATURE_NAMES_KR[i] for i in order]
        vals_sorted  = mean_abs[order]

        axes[cls_idx].barh(names_sorted, vals_sorted, color=color, alpha=0.85)
        axes[cls_idx].set_title(f'{cls_name} 분류 피처 중요도', fontsize=13, fontweight='bold')
        axes[cls_idx].set_xlabel('평균 |SHAP 값|', fontsize=10)
        axes[cls_idx].tick_params(axis='y', labelsize=8)
        axes[cls_idx].spines['top'].set_visible(False)
        axes[cls_idx].spines['right'].set_visible(False)

    plt.suptitle('클래스별 Tabular 피처 중요도 (5-Fold SHAP)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    path1 = f'{OUT_DIR}/shap_by_class.png'
    plt.savefig(path1, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'\n저장: {path1}')

    # ── 2. 전체 평균 중요도 ──
    mean_all     = np.abs(all_shap).mean(axis=(0, 2))
    order        = np.argsort(mean_all)[::-1]
    names_sorted = [FEATURE_NAMES_KR[i] for i in order]
    vals_sorted  = mean_all[order]

    fig, ax = plt.subplots(figsize=(10, 8))
    bar_colors = ['#F44336' if v > np.median(vals_sorted) else '#90A4AE' for v in vals_sorted]
    ax.barh(names_sorted[::-1], vals_sorted[::-1], color=bar_colors[::-1], alpha=0.9)
    ax.set_title('전체 피처 중요도 (3클래스 평균 |SHAP|)', fontsize=13, fontweight='bold')
    ax.set_xlabel('평균 |SHAP 값|', fontsize=10)
    ax.axvline(np.median(vals_sorted), color='gray', linestyle='--', alpha=0.5, label='중앙값')
    ax.legend(fontsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    path2 = f'{OUT_DIR}/shap_overall.png'
    plt.savefig(path2, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'저장: {path2}')

    print('\n=== 전체 피처 중요도 순위 ===')
    for rank, idx in enumerate(order):
        print(f'  {rank+1:2d}. {FEATURE_NAMES_KR[idx]:20s} {mean_all[idx]:.4f}')

if __name__ == '__main__':
    main()
