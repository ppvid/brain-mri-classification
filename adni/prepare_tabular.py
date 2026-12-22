import pandas as pd
import numpy as np

# ──────────────────────────────────────────
# 경로 설정 (본인 환경에 맞게 수정)
# ──────────────────────────────────────────
DATA_DIR    = "./data/adni/"
OUTPUT_PATH = DATA_DIR + "tabular_merged.csv"

ADSL_PATH   = DATA_DIR + "ADSL.csv"
UCSF_PATH   = DATA_DIR + "UCSFFSX51_ADNI1_3T.csv"
IMG_1Y_PATH = DATA_DIR + "ADNI1_Complete_1Yr_3T_5_22_2026.csv"
IMG_2Y_PATH = DATA_DIR + "ADNI1_Complete_2Yr_3T_5_22_2026.csv"

# ──────────────────────────────────────────
# 1. 우리 피험자 목록 (119명)
# ──────────────────────────────────────────
df1y = pd.read_csv(IMG_1Y_PATH)
df2y = pd.read_csv(IMG_2Y_PATH)
our_subjects = set(df1y['Subject']) | set(df2y['Subject'])

def ptid_to_rid(ptid):
    return int(ptid.split('_S_')[1])

our_rid_to_ptid = {ptid_to_rid(p): p for p in our_subjects}
our_rids = set(our_rid_to_ptid.keys())
print(f"[1] 피험자 수: {len(our_subjects)}명")

# ──────────────────────────────────────────
# 2. ADSL (baseline 임상 피처)
# ──────────────────────────────────────────
adsl = pd.read_csv(ADSL_PATH, low_memory=False)
adsl_f = adsl[adsl['SUBJID'].isin(our_rids)].copy()

# 타겟 레이블
adsl_f['DX'] = adsl_f['DX'].map({'CN': 0, 'MCI': 1, 'DEM': 2})

# APOE4 allele 수 (0/1/2)
adsl_f['APOE4'] = adsl_f['APOE'].apply(
    lambda x: str(x).upper().count('E4') if pd.notna(x) else np.nan
)

# 성별 이진화
adsl_f['SEX_BIN'] = (adsl_f['SEX'] == 'Male').astype(int)

adsl_f = adsl_f[[
    'SUBJID',                            # RID (병합 키)
    'DX',                                # 타겟
    'AGE', 'SEX_BIN', 'EDUC',           # 인구통계
    'APOE4',                             # 유전자
    'CDRSB', 'MMSCORE', 'ADASTT13',     # 핵심 임상
    'FAQTOTAL', 'GDTOTAL',              # 기능/정서
    'LDELTOTL', 'LIMMTOTL',             # 논리 기억
    'RAVLTIMM', 'RAVLTLRN', 'RAVLTFG', # RAVLT
    'TRABSCOR', 'DIGITSCR',             # 실행기능
]].rename(columns={'SUBJID': 'RID'})

adsl_f['PTID'] = adsl_f['RID'].map(our_rid_to_ptid)
print(f"[2] ADSL 로드: {len(adsl_f)}명, DX 분포: {adsl_f['DX'].value_counts().to_dict()}")

# ──────────────────────────────────────────
# 3. UCSFFSX51 (시점별 MRI 수치)
# ──────────────────────────────────────────
ucsf = pd.read_csv(UCSF_PATH, low_memory=False)
ucsf_f = ucsf[ucsf['RID'].isin(our_rids)].copy()

ucsf_rename = {
    'ST29SV' : 'Left_Hippocampus',
    'ST88SV' : 'Right_Hippocampus',
    'ST30SV' : 'Left_Entorhinal',
    'ST89SV' : 'Right_Entorhinal',
    'ST11SV' : 'Left_Amygdala',
    'ST70SV' : 'Right_Amygdala',
    'ST17SV' : 'Left_Ventricle',    # 수정: ST17SV
    'ST76SV' : 'Right_Ventricle',   # 수정: ST76SV
    'ST152SV': 'Left_WholeBrain',
    'ST153SV': 'Right_WholeBrain',
    'ST155SV': 'ICV',
}

ucsf_f = ucsf_f[['RID', 'VISCODE'] + list(ucsf_rename.keys())].rename(columns=ucsf_rename)

# 좌우 평균 + ICV 정규화
for struct in ['Hippocampus', 'Entorhinal', 'Amygdala', 'Ventricle', 'WholeBrain']:
    ucsf_f[struct]            = (ucsf_f[f'Left_{struct}'] + ucsf_f[f'Right_{struct}']) / 2
    ucsf_f[f'{struct}_norm']  = ucsf_f[struct] / ucsf_f['ICV']

ucsf_f['PTID'] = ucsf_f['RID'].map(our_rid_to_ptid)
print(f"[3] UCSF 로드: {ucsf_f['RID'].nunique()}명, {len(ucsf_f)}행")
print(f"    시점 분포: {ucsf_f['VISCODE'].value_counts().to_dict()}")

# ──────────────────────────────────────────
# 4. UCSF(시점별) + ADSL(baseline) 병합
# ──────────────────────────────────────────
merged = ucsf_f.merge(adsl_f, on=['RID', 'PTID'], how='left')
print(f"[4] tabular 병합: {len(merged)}행, {merged['PTID'].nunique()}명")

# ──────────────────────────────────────────
# 5. 이미지 메타데이터 병합 (Image Data ID)
# ──────────────────────────────────────────
img_meta = pd.concat([df1y, df2y]).drop_duplicates(subset=['Subject', 'Visit'])
img_meta['RID']     = img_meta['Subject'].apply(ptid_to_rid)
img_meta['VISCODE'] = img_meta['Visit']
img_meta = img_meta[['RID', 'VISCODE', 'Image Data ID', 'Subject']].dropna(subset=['VISCODE'])

final = merged.merge(img_meta[['RID', 'VISCODE', 'Image Data ID']],
                     on=['RID', 'VISCODE'], how='inner')

print(f"[5] 이미지 메타 병합: {len(final)}행, {final['PTID'].nunique()}명")
print(f"    시점 분포: {final['VISCODE'].value_counts().to_dict()}")

# ──────────────────────────────────────────
# 6. 결측치 확인 및 저장
# ──────────────────────────────────────────
missing = final.isnull().sum()
missing = missing[missing > 0]
if len(missing) > 0:
    print(f"\n[6] 결측치 있는 컬럼:\n{missing}")
else:
    print(f"\n[6] 결측치 없음 ✅")

final.to_csv(OUTPUT_PATH, index=False)
print(f"\n[7] 저장 완료: {OUTPUT_PATH}")
print(f"    최종 shape: {final.shape}")
print(f"\n    컬럼 목록:")
for c in final.columns:
    print(f"      {c}")
