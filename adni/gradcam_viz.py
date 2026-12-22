import sys
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import nibabel as nib
from scipy.ndimage import zoom
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.font_manager as fm
import os

sys.path.insert(0, './data/ADNI/MedicalNet')
sys.path.insert(0, './data/ADNI')

from dataset import ADNIDataset, TABULAR_COLS, preprocess_df, find_nii_path, load_and_preprocess
from model import ADNIClassifier

# ── 한글 폰트 ──
def set_korean_font():
    candidates = [
        '/System/Library/Fonts/Supplemental/AppleGothic.ttf',
        '/System/Library/Fonts/AppleSDGothicNeo.ttc',
        '/Library/Fonts/NanumGothic.ttf',
    ]
    for path in candidates:
        if os.path.exists(path):
            fm.fontManager.addfont(path)
            prop = fm.FontProperties(fname=path)
            plt.rcParams['font.family'] = prop.get_name()
            plt.rcParams['axes.unicode_minus'] = False
            return
set_korean_font()

TABULAR_PATH = './data/adni/tabular_merged_1Y.csv'
IMG_DIR      = './data/ADNI/ADNI 3'
CKPT         = './data/ADNI/checkpoints/best_fold1.pth'
OUT_DIR      = './data/ADNI'
TARGET_SHAPE = (96, 114, 96)
DEVICE       = torch.device('cpu')

CLASS_NAMES = ['CN (정상)', 'MCI (경도인지장애)', 'AD (알츠하이머)']
CLASS_COLORS = ['#2196F3', '#FF9800', '#F44336']


# ── Grad-CAM hook ──
class GradCAM3D:
    def __init__(self, model):
        self.model      = model
        self.gradients  = None
        self.activations = None
        # MedicalNet ResNet18 마지막 레이어
        target_layer = model.img_encoder.backbone.layer4
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, image, tabular, class_idx):
        self.model.zero_grad()
        output = self.model(image, tabular)
        score  = output[0, class_idx]
        score.backward()

        # GAP으로 채널별 가중치
        weights = self.gradients.mean(dim=(2, 3, 4), keepdim=True)  # (1, C, 1, 1, 1)
        cam     = (weights * self.activations).sum(dim=1, keepdim=True)  # (1, 1, d, h, w)
        cam     = F.relu(cam)
        cam     = cam.squeeze().numpy()

        # 원본 크기로 업샘플
        zoom_factors = [t / s for t, s in zip(TARGET_SHAPE, cam.shape)]
        cam = zoom(cam, zoom_factors, order=1)

        # 정규화
        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        return cam, output.softmax(dim=1)[0].detach().numpy()


def plot_gradcam(mri, cam, subject, true_label, pred_probs, save_path):
    """3방향 슬라이스에 Grad-CAM 오버레이"""
    pred_label = np.argmax(pred_probs)

    # 각 축 중앙 슬라이스
    cx, cy, cz = [s // 2 for s in mri.shape]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.patch.set_facecolor('#0F0F0F')

    slice_info = [
        ('Axial (축방향)',    mri[:, :, cz], cam[:, :, cz]),
        ('Coronal (관상면)',  mri[:, cy, :], cam[:, cy, :]),
        ('Sagittal (시상면)', mri[cx, :, :], cam[cx, :, :]),
    ]

    red_alpha = LinearSegmentedColormap.from_list(
        'red_alpha', [(0,0,0,0), (1,0.2,0,0.3), (1,0,0,0.85)]
    )

    for col, (title, mri_slice, cam_slice) in enumerate(slice_info):
        # 위쪽 행: MRI 원본
        ax_mri = axes[0, col]
        ax_mri.imshow(mri_slice.T, cmap='gray', origin='lower', aspect='auto')
        ax_mri.set_title(title, color='white', fontsize=11, pad=6)
        ax_mri.axis('off')

        # 아래쪽 행: MRI + Grad-CAM 오버레이
        ax_cam = axes[1, col]
        ax_cam.imshow(mri_slice.T, cmap='gray', origin='lower', aspect='auto')
        ax_cam.imshow(cam_slice.T, cmap=red_alpha, origin='lower', aspect='auto',
                      vmin=0, vmax=1)
        ax_cam.axis('off')

    axes[0, 1].set_title(f'Axial / Coronal / Sagittal 슬라이스\n{slice_info[1][0]}',
                          color='white', fontsize=11, pad=6)

    # 타이틀
    correct = '✓' if pred_label == true_label else '✗'
    title_color = CLASS_COLORS[true_label]
    fig.suptitle(
        f'{subject}\n'
        f'실제: {CLASS_NAMES[true_label]}  |  '
        f'예측: {CLASS_NAMES[pred_label]} {correct}\n'
        f'CN: {pred_probs[0]:.2f}  MCI: {pred_probs[1]:.2f}  AD: {pred_probs[2]:.2f}',
        color='white', fontsize=13, fontweight='bold', y=0.98
    )

    # 행 라벨
    axes[0, 0].set_ylabel('원본 MRI', color='white', fontsize=11, labelpad=8)
    axes[1, 0].set_ylabel('Grad-CAM 오버레이', color='white', fontsize=11, labelpad=8)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='#0F0F0F')
    plt.close()
    print(f'저장: {save_path}')


def main():
    df = pd.read_csv(TABULAR_PATH)
    df = preprocess_df(df).reset_index(drop=True)

    # fold 1 val 피험자 (GroupKFold 재현)
    from sklearn.model_selection import GroupKFold
    groups = df['Subject'].values
    labels = df['DX_label'].values
    gkf    = GroupKFold(n_splits=5)
    _, val_idx = next(iter(gkf.split(df, labels, groups)))
    val_df = df.iloc[val_idx].reset_index(drop=True)

    # 전처리
    train_df = df.iloc[list(set(range(len(df))) - set(val_idx))].reset_index(drop=True)
    train_ds = ADNIDataset(train_df, img_dir=IMG_DIR, augment=False)
    val_ds   = ADNIDataset(val_df,   img_dir=IMG_DIR, augment=False)
    val_ds.tab_mean = train_ds.tab_mean
    val_ds.tab_std  = train_ds.tab_std

    # 모델 로드
    model = ADNIClassifier(mode='fusion').to(DEVICE)
    model.load_state_dict(torch.load(CKPT, map_location=DEVICE, weights_only=False))
    model.eval()

    gradcam = GradCAM3D(model)

    # CN/MCI/AD 각 1명씩 — 이미지 있는 피험자 중 첫 번째
    selected = {}
    for i in range(len(val_ds)):
        sample = val_ds[i]
        label  = sample['label'].item()
        if label not in selected and sample['img_found']:
            selected[label] = i
        if len(selected) == 3:
            break

    print(f'선택된 피험자: {[(k, val_ds.df.iloc[v]["Subject"]) for k, v in selected.items()]}')

    for label, idx in sorted(selected.items()):
        sample  = val_ds[idx]
        row     = val_ds.df.iloc[idx]
        subject = row['Subject']
        image_id = str(row['ImageID']).replace('I', '')

        image   = sample['image'].unsqueeze(0)   # (1,1,96,114,96)
        tabular = sample['tabular'].unsqueeze(0)  # (1,20)

        cam, probs = gradcam.generate(image, tabular, class_idx=label)

        # 원본 MRI 로드
        nii_path = find_nii_path(IMG_DIR, subject, image_id)
        mri_raw  = load_and_preprocess(nii_path)

        save_path = f'{OUT_DIR}/gradcam_{["CN","MCI","AD"][label]}_{subject}.png'
        plot_gradcam(mri_raw, cam, subject, label, probs, save_path)

    print('\n완료! 3개 파일 저장됨')


if __name__ == '__main__':
    main()
