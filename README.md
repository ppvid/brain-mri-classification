# Brain MRI classification

뇌 MRI로 종양 등급(HGG/LGG)과 치매 단계(CN/MCI/AD)를 분류하고, 모델이 무엇을 보고 판단했는지 Grad-CAM과 SHAP으로 확인한 바이오헬스 수업 팀 프로젝트입니다.

| 경로 | 내용 |
|---|---|
| `brats/resnet3d_5foldcv.ipynb` | BraTS, 3D ResNet, 5-fold 교차검증 |
| `adni/prepare_tabular.py`, `dataset.py` | 임상 수치 정리, 영상 전처리 |
| `adni/train.py`, `train_resume.py` | 영상과 수치를 함께 쓰는 모델 학습 |
| `adni/gradcam_viz.py`, `shap_*.py` | 판단 근거 확인 |

## 데이터
BraTS와 ADNI 데이터는 넣지 않았습니다. 각 기관에서 직접 신청해 받아야 합니다. 노트북 실행 결과도 지웠습니다. 코드의 `./data/` 경로는 받은 위치에 맞게 바꿔 주세요.

## 아직 부족한 점
`adni/` 코드가 불러오는 `model.py`(ADNIClassifier)가 빠져 있어, 추가하기 전에는 ADNI 학습이 실행되지 않습니다. 연구용이며 진단에 쓸 수 없습니다.

## 발표자료
[docs/presentation.pdf](docs/presentation.pdf): 이름이 있는 표지와 공개하기 어려운 장은 뺐습니다.
