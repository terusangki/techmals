# techmals
Organic Animal AI Matching System - Face Crop + Pattern + Multimodal + Public API

# Techmals — 유기동물 AI 매칭 시스템

> 실종 동물 사진과 보호소 동물 사진을 AI로 대조해 같은 개체인지 판별하는 시스템.  
> 2022년에 기획한 프로젝트를 2024년부터 현재까지 직접 구현해보고 있는 프로젝트입니다.

---

## 프로젝트 개요

기존 실종 동물 찾기 서비스는 안면 사진만을 비교합니다.  
Techmals는 **얼굴 + 신체 무늬 패턴 + 울음소리**를 동시에 활용해 개체를 식별하며,  
전국 보호소 공공 API와 연동해 실시간으로 유사 동물 TOP 5를 검색합니다.

---

## 주요 기능

| 단계 | 기능 | 설명 |
|------|------|------|
| Step 1 | YOLOv8 얼굴 크롭 | 배경/자세 노이즈 제거 |
| Step 2 | 무늬 패턴 지문화 | 얼굴 브랜치 + 패턴 브랜치 Multi-branch 구조 |
| Step 3 | 멀티모달 융합 | 이미지 + 울음소리(MFCC) 동시 분석 |
| Step 4 | 공공 API 연동 | 전국 보호소 실시간 매칭, 유사 동물 TOP 5 반환 |

---

## 모델 구조

```
입력 사진
  ├── 얼굴 크롭 이미지 → EfficientNet-B0 (얼굴 브랜치) → 128차원 벡터
  └── 전신 이미지     → EfficientNet-B0 (패턴 브랜치) → 128차원 벡터
                                  ↓
                        concat (256차원) → Fusion FC → 64차원
                                  ↓
울음소리 (선택)  → MFCC 추출 → AudioEmbedder → 128차원 벡터
                                  ↓
                        concat → Fusion FC → 64차원 → 코사인 유사도
```

---

## 기술 스택

| 분류 | 기술 |
|------|------|
| 언어 | Python 3.12 |
| 딥러닝 | PyTorch, timm (EfficientNet-B0) |
| 객체 탐지 | Ultralytics YOLOv8n |
| 손실함수 | Triplet Margin Loss |
| 벡터 검색 | FAISS (IndexFlatIP) |
| 오디오 | librosa (MFCC) |
| 데모 UI | Gradio |
| 공공 API | 농림축산식품부 국가동물보호정보시스템 v2 |
| 데이터셋 | Oxford-IIIT Pet Dataset (37종, 7,300장) |
| 개발 환경 | Google Colab T4 GPU |

---

## 실행 방법

### 1. 환경 설정

```bash
pip install torch torchvision timm gradio ultralytics librosa faiss-cpu
```

### 2. API 키 설정

[data.go.kr](https://www.data.go.kr)에서 **국가동물보호정보시스템 구조동물 조회 서비스** 신청 후  
발급받은 키를 아래와 같이 설정합니다.

```python
API_KEY = "YOUR_API_KEY_HERE"
```

### 3. 노트북 실행

Google Colab에서 `techmals_clean.ipynb`를 순서대로 실행합니다.

```
셀 1~4   : 환경 설정 및 데이터셋 준비
셀 5~9   : v1 Siamese Network 학습
셀 10~13 : v2 EfficientNet + Triplet Loss 학습
셀 14~16 : Step 1 YOLOv8 얼굴 크롭
셀 17~24 : Step 2 Multi-branch 패턴 지문화 학습
셀 25~30 : Step 3 멀티모달 융합
셀 31~35 : Step 4 공공 API 연동 및 최종 데모
```

---

## 모델 발전 과정

### v1 — Siamese Network

- 백본: ResNet18
- 손실함수: Contrastive Loss
- 문제: 흰 강아지 vs 검은 고양이도 60~70% 유사도 출력
- 원인: 품종 수준 학습, 배경 노이즈, margin 부족

### v2 — EfficientNet + Triplet Loss

- 백본: EfficientNet-B0
- 손실함수: Triplet Margin Loss (margin=0.5)
- L2 정규화 + 코사인 유사도 적용
- 데이터 기반 임계값 자동 탐색 (82%)

### v3 — Multi-branch + 멀티모달 + 공공 API

- 얼굴 브랜치 + 패턴 브랜치 동시 학습
- YOLOv8 얼굴 자동 크롭
- 울음소리 MFCC 융합
- 전국 보호소 실시간 매칭

---

## 데이터셋

- **Oxford-IIIT Pet Dataset**
  - 출처: https://www.robots.ox.ac.uk/~vgg/data/pets/
  - 구성: 개 + 고양이 37개 품종, 약 7,300장
  - 학습 방식: Triplet (anchor / positive / negative)

---

## 한계점 및 개선 방향

| 한계 | 원인 | 개선 방향 |
|------|------|-----------|
| 다른 구도에서 같은 개체 미인식 | 품종 수준 학습 | 개체별 Re-ID 데이터셋 활용 |
| 보호소 DB 60마리 수준 | API 호출 제한 | 페이지 수 확대, 정기 업데이트 |
| 공고 링크 오류 | boardNo 형식 불일치 | noticeNo 기반 URL 재설계 |
| 시간 경과 변화 미반영 | 미구현 | GAN 기반 외형 변화 추정 |

---

## 참고 자료

- Oxford-IIIT Pet Dataset
- DogFaceNet (개 얼굴 인식)
- FaceNet: A Unified Embedding for Face Recognition (Triplet Loss 원논문)
- Ultralytics YOLOv8 공식 문서
- 농림축산식품부 공공데이터 API
