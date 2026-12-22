import sys
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold
from sklearn.metrics import classification_report
import xgboost as xgb

sys.path.insert(0, './data/ADNI/MedicalNet')
sys.path.insert(0, './data/ADNI')

from dataset import preprocess_df
from model import ADNIClassifier
from dataset import TABULAR_COLS

TABULAR_PATH = './data/adni/tabular_merged_1Y.csv'
OUT_DIR      = './data/ADNI'

FEATURE_NAMES_KR = [
    '해마 부피', '편도체 부피', '내후각피질 부피', '측뇌실 부피', '중간측두엽 부피', '전체뇌 부피',
    '나이', '성별', '교육연수', 'APOE ε4',
    'CDR-SB', 'MMSE', 'ADAS-13', 'FAQ', '우울척도(GDS)',
    '논리기억 지연', '논리기억 즉각', 'RAVLT 즉각', 'RAVLT 학습', 'Trail Making B'
]

def main():
    df = pd.read_csv(TABULAR_PATH)
    df = preprocess_df(df)

    X      = df[TABULAR_COLS].values.astype(float)
    y      = df['DX_label'].values
    groups = df['Subject'].values
    gkf    = GroupKFold(n_splits=5)

    all_shap  = []   # (N, 20, 3)
    all_preds = []
    all_true  = []

    for fold, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        model = xgb.XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            eval_metric='mlogloss', random_state=42
        )
        model.fit(X_train, y_train)

        preds = model.predict(X_val)
        acc   = (preds == y_val).mean()
        print(f'Fold {fold+1} XGB Acc: {acc:.3f}')
        all_preds.extend(preds)
        all_true.extend(y_val)

        # SHAP TreeExplainer — 빠르고 정확
        explainer   = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_val)
        # shap_values: (N_val, 20, 3)
        all_shap.append(shap_values)

    all_shap = np.concatenate(all_shap, axis=0)  # (N_total, 20, 3)

    print('\n=== XGBoost 5-Fold CV 결과 ===')
    print(classification_report(all_true, all_preds, target_names=['CN', 'MCI', 'AD']))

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

    plt.suptitle('클래스별 Tabular 피처 중요도 (XGBoost SHAP)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    path1 = f'{OUT_DIR}/shap_by_class.png'
    plt.savefig(path1, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'저장: {path1}')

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
