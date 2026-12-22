import sys
import numpy as np
import pandas as pd
import torch
import shap
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from sklearn.model_selection import GroupKFold

sys.path.insert(0, './data/ADNI/MedicalNet')
sys.path.insert(0, './data/ADNI')

from dataset import ADNIDataset, TABULAR_COLS
from model import ADNIClassifier

TABULAR_PATH = './data/adni/tabular_merged_1Y.csv'
IMG_DIR      = './data/ADNI/ADNI 3'
CKPT_DIR     = './data/ADNI/checkpoints'
OUT_DIR      = './data/ADNI'
DEVICE       = torch.device('cpu')  # SHAP은 CPU에서 안정적

TABULAR_COLS_KR = {
    'Hippocampus_norm'      : '해마 부피',
    'Amygdala_norm'         : '편도체 부피',
    'Entorhinal_norm'       : '내후각피질 부피',
    'LateralVentricle_norm' : '측뇌실 부피',
    'MidTemp_norm'          : '중간측두엽 부피',
    'WholeBrain_norm'       : '전체뇌 부피',
    'AGE'                   : '나이',
    'SEX'                   : '성별',
    'EDUC'                  : '교육연수',
    'APOE'                  : 'APOE ε4',
    'CDRSB'                 : 'CDR-SB',
    'MMSCORE'               : 'MMSE',
    'ADASTT13'              : 'ADAS-13',
    'FAQTOTAL'              : 'FAQ',
    'GDTOTAL'               : '우울척도(GDS)',
    'LDELTOTL'              : '논리기억 지연',
    'LIMMTOTL'              : '논리기억 즉각',
    'RAVLTIMM'              : 'RAVLT 즉각',
    'RAVLTLRN'              : 'RAVLT 학습',
    'TRABSCOR'              : 'Trail Making B',
}
FEATURE_NAMES_KR = [TABULAR_COLS_KR[c] for c in TABULAR_COLS]

def main():
    df     = pd.read_csv(TABULAR_PATH)
    groups = df['Subject'].values
    labels = df['DX_label'].values
    gkf    = GroupKFold(n_splits=5)

    all_shap_values = []  # (N, 20, 3)
    all_tab_data    = []  # (N, 20)

    for fold, (train_idx, val_idx) in enumerate(gkf.split(df, labels, groups)):
        ckpt = f'{CKPT_DIR}/best_fold{fold+1}.pth'
        print(f'Fold {fold+1} SHAP 계산 중...')

        train_df = df.iloc[train_idx]
        val_df   = df.iloc[val_idx]

        train_dataset = ADNIDataset(train_df, img_dir=IMG_DIR, augment=False)
        val_dataset   = ADNIDataset(val_df,   img_dir=IMG_DIR, augment=False)
        val_dataset.tab_mean = train_dataset.tab_mean
        val_dataset.tab_std  = train_dataset.tab_std

        # tabular 정규화된 값 수집
        tab_vals = np.stack([
            val_dataset[i]['tabular'].numpy() for i in range(len(val_dataset))
        ])

        # 모델 로드
        model = ADNIClassifier(mode='fusion').to(DEVICE)
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=False))
        model.eval()

        # tabular only wrapper (이미지는 0으로 고정)
        img_zero = torch.zeros(1, 1, 96, 114, 96)

        def tab_predict(tab_np):
            tab_t = torch.tensor(tab_np, dtype=torch.float32)
            imgs  = img_zero.expand(len(tab_np), -1, -1, -1, -1)
            with torch.no_grad():
                out = model(imgs, tab_t)
                prob = torch.softmax(out, dim=1).numpy()
            return prob

        # SHAP KernelExplainer (배경: train tabular 샘플 50개)
        train_tab = np.stack([
            train_dataset[i]['tabular'].numpy() for i in range(len(train_dataset))
        ])
        bg = shap.sample(train_tab, min(50, len(train_tab)))
        explainer   = shap.KernelExplainer(tab_predict, bg)
        shap_values = explainer.shap_values(tab_vals, nsamples=100)
        # shap_values: list of 3 arrays (one per class), each (N_val, 20)

        shap_3d = np.stack(shap_values, axis=2)  # (N_val, 20, 3)
        all_shap_values.append(shap_3d)
        all_tab_data.append(tab_vals)

    # 전체 fold 합산
    all_shap = np.concatenate(all_shap_values, axis=0)  # (N_total, 20, 3)
    all_tabs = np.concatenate(all_tab_data,    axis=0)  # (N_total, 20)

    class_names = ['CN', 'MCI', 'AD']
    colors      = ['#2196F3', '#FF9800', '#F44336']

    # ── 1. 클래스별 피처 중요도 (절댓값 평균) ──
    fig, axes = plt.subplots(1, 3, figsize=(18, 7))
    for cls_idx, (cls_name, color) in enumerate(zip(class_names, colors)):
        mean_abs = np.abs(all_shap[:, :, cls_idx]).mean(axis=0)
        order    = np.argsort(mean_abs)
        names_sorted = [FEATURE_NAMES_KR[i] for i in order]
        vals_sorted  = mean_abs[order]

        axes[cls_idx].barh(names_sorted, vals_sorted, color=color, alpha=0.85)
        axes[cls_idx].set_title(f'{cls_name} 분류 피처 중요도', fontsize=14, fontweight='bold')
        axes[cls_idx].set_xlabel('평균 |SHAP 값|', fontsize=11)
        axes[cls_idx].tick_params(axis='y', labelsize=9)
        axes[cls_idx].spines['top'].set_visible(False)
        axes[cls_idx].spines['right'].set_visible(False)

    plt.suptitle('클래스별 Tabular 피처 중요도 (5-Fold SHAP)', fontsize=15, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(f'{OUT_DIR}/shap_by_class.png', dpi=150, bbox_inches='tight')
    plt.close()
    print('저장: shap_by_class.png')

    # ── 2. 전체 평균 중요도 (3클래스 합산) ──
    mean_all = np.abs(all_shap).mean(axis=(0, 2))  # (20,)
    order    = np.argsort(mean_all)[::-1]
    names_sorted = [FEATURE_NAMES_KR[i] for i in order]
    vals_sorted  = mean_all[order]

    fig, ax = plt.subplots(figsize=(10, 8))
    bar_colors = ['#F44336' if v > np.median(vals_sorted) else '#90A4AE' for v in vals_sorted]
    ax.barh(names_sorted[::-1], vals_sorted[::-1], color=bar_colors[::-1], alpha=0.9)
    ax.set_title('전체 피처 중요도 (3클래스 평균 |SHAP|)', fontsize=14, fontweight='bold')
    ax.set_xlabel('평균 |SHAP 값|', fontsize=11)
    ax.axvline(np.median(vals_sorted), color='gray', linestyle='--', alpha=0.5, label='중앙값')
    ax.legend(fontsize=10)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig(f'{OUT_DIR}/shap_overall.png', dpi=150, bbox_inches='tight')
    plt.close()
    print('저장: shap_overall.png')

    # ── 3. 수치 출력 ──
    print('\n=== 전체 피처 중요도 순위 ===')
    for rank, idx in enumerate(order):
        print(f'  {rank+1:2d}. {FEATURE_NAMES_KR[idx]:20s} {mean_all[idx]:.4f}')

if __name__ == '__main__':
    main()
