import os
import glob
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import nibabel as nib
from scipy.ndimage import zoom
import torchio as tio

# ──────────────────────────────────────────
# 설정
# ──────────────────────────────────────────
IMG_DIR      = "./data/ADNI/ADNI 3"
TABULAR_PATH = "./data/adni/tabular_merged_1Y.csv"
TARGET_SHAPE = (96, 114, 96)

TABULAR_COLS = [
    'Hippocampus_norm', 'Amygdala_norm', 'Entorhinal_norm',
    'LateralVentricle_norm', 'MidTemp_norm', 'WholeBrain_norm',
    'AGE', 'SEX', 'EDUC', 'APOE',
    'CDRSB', 'MMSCORE', 'ADASTT13',
    'FAQTOTAL', 'GDTOTAL',
    'LDELTOTL', 'LIMMTOTL',
    'RAVLTIMM', 'RAVLTLRN',
    'TRABSCOR',
]
# 총 20개 → model.py TABULAR_DIM = 20


def preprocess_df(df):
    """문자열 컬럼 숫자 변환"""
    df = df.copy()
    # SEX: Female=0, Male=1
    df['SEX'] = df['SEX'].map({'Female': 0, 'Male': 1}).fillna(0).astype(float)
    # APOE: ε4 allele 수 (0/1/2)
    df['APOE'] = df['APOE'].apply(lambda v: str(v).count('ε4')).astype(float)
    return df


def find_nii_path(img_dir, ptid, image_id):
    image_id_str = str(image_id).replace('I', '')

    pattern = os.path.join(img_dir, ptid, '*', '*', f'I{image_id_str}', '*.nii*')
    matches = glob.glob(pattern)
    if matches:
        return matches[0]

    pattern2 = os.path.join(img_dir, ptid, '*', '*', '*', f'*I{image_id_str}*.nii*')
    matches2 = glob.glob(pattern2)
    if matches2:
        return matches2[0]

    return None


def load_and_preprocess(nii_path, target_shape=TARGET_SHAPE):
    img  = nib.load(nii_path)
    data = img.get_fdata(dtype=np.float32)

    zoom_factors = [t / s for t, s in zip(target_shape, data.shape[:3])]
    data = zoom(data, zoom_factors, order=1)

    mean, std = data.mean(), data.std()
    if std > 0:
        data = (data - mean) / std

    return data.astype(np.float32)


train_transform = tio.Compose([
    tio.RandomFlip(axes=('LR',)),
    tio.RandomAffine(degrees=10, translation=5),
    tio.RandomNoise(std=0.05),
    tio.RandomBlur(std=(0, 0.5)),
    tio.RandomGamma(),
])


class ADNIDataset(Dataset):
    def __init__(self, df, img_dir=IMG_DIR, augment=False):
        # 문자열 → 숫자 변환 먼저
        df = preprocess_df(df).reset_index(drop=True)

        self.df      = df
        self.img_dir = img_dir
        self.augment = augment

        # 변환 완료 후 정규화 통계 계산
        self.tab_mean = df[TABULAR_COLS].mean()
        self.tab_std  = df[TABULAR_COLS].std().replace(0, 1)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        label    = int(row['DX_label'])
        image_id = str(row['ImageID']).replace('I', '')
        ptid     = str(row['Subject'])

        # tabular 피처
        tab = row[TABULAR_COLS].values.astype(np.float32)
        tab = (tab - self.tab_mean.values) / self.tab_std.values
        tab_tensor = torch.tensor(tab, dtype=torch.float32)

        # MRI 이미지
        nii_path = find_nii_path(self.img_dir, ptid, image_id)

        if nii_path is None:
            img_tensor = torch.zeros(1, *TARGET_SHAPE, dtype=torch.float32)
            img_found  = False
        else:
            data = load_and_preprocess(nii_path)
            if self.augment:
                subject = tio.Subject(
                    image=tio.ScalarImage(tensor=torch.tensor(data).unsqueeze(0))
                )
                subject = train_transform(subject)
                data = subject['image'].data.squeeze(0).numpy()
            img_tensor = torch.tensor(data, dtype=torch.float32).unsqueeze(0)
            img_found  = True

        return {
            'image'    : img_tensor,   # (1, 96, 114, 96)
            'tabular'  : tab_tensor,   # (20,)
            'label'    : torch.tensor(label, dtype=torch.long),
            'ptid'     : ptid,
            'viscode'  : str(row['VISCODE']),
            'img_found': img_found,
        }


if __name__ == '__main__':
    df = pd.read_csv(TABULAR_PATH)
    print(f"전체 데이터: {len(df)}행, {df['Subject'].nunique()}명")
    print(f"DX_label 분포: {df['DX_label'].value_counts().sort_index().to_dict()}")
    print(f"tabular 피처 수: {len(TABULAR_COLS)}")
    print()

    dataset = ADNIDataset(df, augment=False)
    sample  = dataset[0]
    print(f"image shape  : {sample['image'].shape}")
    print(f"tabular shape: {sample['tabular'].shape}")
    print(f"label        : {sample['label']}")
    print(f"ptid         : {sample['ptid']}")
    print(f"img_found    : {sample['img_found']}")
