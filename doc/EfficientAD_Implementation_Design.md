# EfficientAD 구현을 위한 통합 설계 명세서

## 1. 개요 (Overview)

본 문서는 "EfficientAD" 논문의 내용에 최대한 부합하는 구현을 목표로, 시스템의 아키텍처, 데이터 파이프라인, 학습 및 추론 프로세스, 그리고 개발 환경을 통합적으로 설계하고 명세합니다. `EfficientAD 논문 분석 및 구현_.md`와 `EfficientAD 구현을 위한 4+1 View 아키텍처 설계.md` 문서의 핵심 내용을 종합하여, 실제 구현을 위한 구체적인 지침을 제공합니다.

### 1.1. 목표

*   **논문 충실성:** EfficientAD 논문의 핵심 아키텍처(PDN, 학생-교사, 오토인코더), 손실 함수(Hard Feature Loss, Pretraining Penalty)를 정확하게 구현합니다.
*   **확장성:** 실제 데이터와 가상 데이터를 모두 지원하는 유연한 데이터 파이프라인을 구축하여 다양한 실험과 프로토타이핑을 지원합니다.
*   **성능:** 훈련된 모델을 OpenVINO, ONNX 등 최적화된 형식으로 내보내어 논문에서 제시된 밀리초 수준의 추론 속도를 달성할 수 있는 경로를 마련합니다.
*   **재현성:** `anomalib` 라이브러리의 구현을 참조하되, 논문의 독창적인 개념을 더욱 명확하게 반영하고 알려진 이슈(메모리 누수 등)를 해결하는 견고한 코드를 작성합니다.

## 2. 논리적 관점 (Logical View)

시스템의 핵심 기능은 경량화된 특징 추출기(PDN)를 중심으로, 구조적 이상과 논리적 이상을 동시에 탐지하는 모듈들로 구성됩니다.

| 모듈명 (Module Name) | 주요 기능 (Key Functions) | 관련 기술/라이브러리 |
| :--- | :--- | :--- |
| **데이터 제공자 (DatasetProvider)** | 데이터 소스(실제/가상)에 대한 추상 인터페이스 제공 | PyTorch DataLoader, OpenCV, NumPy, Albumentations |
| **특징 추출기 (PDN)** | - 경량화된 특징 추출 네트워크 (Teacher/Student)<br>- ImageNet 사전 훈련된 모델로부터 지식 증류 | PyTorch, EfficientNet (anomalib 참조) |
| **학생-교사 프레임워크** | - 학생-교사 간 불일치를 통한 **구조적 이상** 탐지 (Local Anomaly Map) | PyTorch |
| **오토인코더 (Autoencoder)** | - 교사 특징 맵 재구성을 통한 **논리적 이상** 탐지 (Global Anomaly Map) | PyTorch |
| **손실 계산 모듈** | - **Hard Feature Loss**, **Pretraining Penalty**, AE Loss 계산 | PyTorch |
| **추론 및 후처리 모듈** | - Local/Global 이상 맵 결합 및 최종 이상 점수 계산<br>- Quantile Normalization 적용 | NumPy, OpenCV |

### 클래스 다이어그램 (Class Diagram)

```mermaid
classDiagram
    direction LR

    class EfficientADSystem {
        +train(config)
        +predict(image, config)
        +export(config)
    }

    class AnomalyDetector {
        -teacher: FeatureExtractor
        -student: FeatureExtractor
        -autoencoder: Autoencoder
        +forward(image, imagenet_image)
        +calculate_loss(teacher_map, student_map, ae_map, imagenet_student_map)
    }

    class DatasetProvider {
        <<Interface>>
        +get_train_loader()
        +get_test_loader()
    }

    class RealDatasetProvider {
        +DatasetProvider
        -root_path: string
        +get_train_loader()
        +get_test_loader()
    }

    class SyntheticDatasetProvider {
        +DatasetProvider
        +generate_normal_image()
        +generate_anomalous_image()
        +get_train_loader()
        +get_test_loader()
    }

    class FeatureExtractor {
        <<Abstract>>
    }

    EfficientADSystem --> AnomalyDetector
    EfficientADSystem --> DatasetProvider
    AnomalyDetector --> FeatureExtractor
```

## 3. 프로세스 관점 (Process View)

### 3.1. 훈련 프로세스 (Training Process)

1.  **설정 로드**: `config.yaml` 파일을 로드하여 모델, 데이터, 훈련 파라미터를 결정합니다.
2.  **데이터 제공자 선택**: `data.source` 설정에 따라 `RealDatasetProvider` 또는 `SyntheticDatasetProvider`를 인스턴스화합니다.
3.  **데이터 로딩**:
    *   정상 훈련 이미지 배치 (`train_batch`)를 로드합니다.
    *   'Pretraining Penalty'를 위해 외부 데이터셋(ImageNette)에서 이미지 배치 (`imagenet_batch`)를 로드합니다.
4.  **Forward Pass**:
    *   고정된 **Teacher**가 `train_batch`에서 특징 맵 `T(I)`를 추출합니다.
    *   훈련 가능한 **Student**가 `train_batch`와 `imagenet_batch`에서 각각 특징 맵 `S(I)`와 `S(P)`를 추출합니다.
    *   **Autoencoder**가 `T(I)`를 입력받아 재구성된 특징 맵 `AE(T(I))`를 생성합니다.
5.  **손실 계산**:
    *   **학생-교사 손실 (L_ST)**:
        *   `Hard Feature Loss`: `T(I)`와 `S(I)`의 차이 맵에서 상위 분위수(e.g., 99.9%)에 해당하는 값들만으로 손실을 계산합니다.
        *   `Pretraining Penalty`: `S(P)`의 L2 norm 제곱을 손실에 더합니다.
    *   **오토인코더 손실 (L_AE)**: `S(I)`와 `AE(T(I))`의 차이를 기반으로 손실을 계산합니다. (논문에 따라, 학생이 AE의 예측 가능한 오류를 학습하도록 유도)
    *   **총 손실**: `L_total = L_ST + L_AE`
6.  **역전파 및 가중치 업데이트**: 계산된 `L_total`을 기반으로 **Student**와 **Autoencoder**의 가중치를 업데이트합니다. **Teacher**의 가중치는 고정됩니다.
7.  **검증**: 에포크 종료 후, 검증 데이터셋으로 Image-level AUROC, Pixel-level AUPRO 등의 성능을 측정합니다. 이때, 메모리 누수를 방지하기 위해 메트릭 계산 후 `.reset()`을 호출해야 합니다.

### 3.2. 추론 프로세스 (Inference Process)

1.  **모델 로드**: 훈련된 `model.ckpt`와 `config.yaml`을 로드합니다.
2.  **이미지 입력**: 검사할 이미지를 입력받습니다.
3.  **Forward Pass**:
    *   Teacher, Student, Autoencoder가 각각 특징 맵을 생성합니다.
4.  **이상 맵 계산**:
    *   **Local Anomaly Map**: `T(I)`와 `S(I)`의 차이를 계산합니다.
    *   **Global Anomaly Map**: `S(I)`와 `AE(T(I))`의 차이를 계산합니다.
5.  **정규화 및 결합**:
    *   Local/Global 이상 맵을 각각 Quantile Normalization을 사용하여 정규화합니다.
    *   정규화된 두 맵을 결합(e.g., 평균)하여 최종 이상 맵을 생성합니다.
6.  **결과 생성**: 최종 이상 맵의 최댓값을 이미지 레벨 이상 점수로 결정하고, 이상 맵 자체는 시각화 결과로 사용합니다.

### 3.3. 모델 내보내기 (Export Process)

1.  **훈련 완료**: `anomalib`의 훈련 파이프라인을 통해 모델 훈련을 완료합니다.
2.  **내보내기 설정**: `config.yaml`에 `optimization.export_mode: openvino` (또는 `onnx`)를 추가합니다.
3.  **자동 변환**: 훈련 종료 시, `anomalib`은 자동으로 `model.xml`/`model.bin` (OpenVINO) 또는 `model.onnx` (ONNX) 파일을 생성합니다.
4.  **배포**: 생성된 모델 파일을 경량 추론 스크립트와 함께 사용하여 PyTorch 프레임워크 오버헤드 없는 고성능 추론을 수행합니다.

## 4. 개발 관점 (Development View)

### 4.1. 디렉토리 구조

```
efficient_ad_project/
├── configs/
│   └── base_config.yaml      # 기본 설정 템플릿
├── data/                     # 데이터셋 루트 디렉토리 (MVTec, VisA 등)
│   └── mvtec/
│       ├── train/
│       └── test/
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── provider.py         # DatasetProvider 인터페이스 및 구현
│   │   └── synthetic.py        # 가상 데이터 생성 로직
│   ├── models/
│   │   ├── __init__.py
│   │   ├── efficient_ad.py     # 순수 PyTorch 모델 (AnomalyDetector)
│   │   └── lightning_model.py  # PyTorch Lightning 래퍼
│   └── utils/
│       ├── loss.py             # Hard Feature Loss 등 손실 함수 구현
│       └── normalization.py    # Quantile Normalization 구현
├── tools/
│   ├── train.py              # 훈련 스크립트
│   ├── inference.py          # 추론 스크립트
│   └── export.py             # 모델 내보내기 스크립트
├── results/                    # 훈련 결과 저장
└── requirements.txt            # 의존성 목록
```

### 4.2. 주요 의존성 (`requirements.txt`)

```
torch
torchvision
anomalib[full]
opencv-python-headless
pyyaml
numpy
albumentations
```

### 4.3. 설정 파일 (`configs/base_config.yaml`)

```yaml
model:
  name: efficient_ad
  model_size: S        # S 또는 M
  lr: 0.0001
  weight_decay: 1.0e-5

data:
  source: real          # 'real' 또는 'synthetic'
  path: ./data/mvtec
  category: bottle
  image_size: [256, 256]
  train_batch_size: 1   # anomalib 구현상 1로 고정 필요
  eval_batch_size: 32
  num_workers: 8
  # ImageNette 경로 (Pretraining Penalty용)
  imagenet_dir: ./data/imagenette2-320

trainer:
  accelerator: "auto"   # "auto", "cpu", "cuda"
  max_epochs: 100
  val_check_interval: 1.0 # 1 에포크마다 검증

normalization:
  normalization_method: cdf # 'min_max' 또는 'cdf' (Quantile)

optimization:
  export_mode: null     # 'openvino' 또는 'onnx'
```

## 5. 물리적 관점 (Physical View)

*   **훈련 환경**:
    *   **하드웨어**: NVIDIA GPU (VRAM 12GB 이상 권장), Multi-core CPU, 32GB 이상 RAM
    *   **소프트웨어**: Ubuntu 20.04+, Python 3.8+, CUDA 11.x, PyTorch 1.10+
*   **추론(배포) 환경**:
    *   **엣지 디바이스**: Intel Core CPU/iGPU (OpenVINO 최적화), NVIDIA Jetson (TensorRT 최적화)
    *   **서버**: 고성능 CPU 또는 GPU
    *   **소프트웨어**: OpenVINO Toolkit, ONNX Runtime, TensorRT 등 최적화된 추론 엔진

## 6. 유스케이스 시나리오 (+1 View)

### 시나리오 1: 가상 데이터로 모델 프로토타이핑

1.  **설정**: `config.yaml`에서 `data.source`를 `synthetic`으로 변경합니다.
2.  **실행**: `python tools/train.py --config configs/base_config.yaml` 실행
3.  **동작**: `SyntheticDatasetProvider`가 동적으로 정상/비정상 이미지를 생성하여 훈련 파이프라인에 주입합니다.
4.  **결과**: 실제 데이터 없이도 모델의 전체 훈련 로직, 손실 함수, 성능 측정 파이프라인을 검증하고 디버깅할 수 있습니다.

### 시나리오 2: 실제 데이터 훈련 및 OpenVINO 배포

1.  **설정**: `config.yaml`에서 `data.source`를 `real`로, `data.path`를 실제 데이터셋 경로로 설정합니다. `optimization.export_mode`를 `openvino`로 설정합니다.
2.  **실행**: `python tools/train.py --config configs/base_config.yaml` 실행
3.  **동작**: 훈련이 정상적으로 완료된 후, `anomalib`이 자동으로 `results` 폴더에 `model.xml`과 `model.bin` 파일을 생성합니다.
4.  **결과**: 생성된 OpenVINO 모델을 사용하여 엣지 디바이스에서 고속 추론을 수행하는 별도의 C++ 또는 Python 애플리케이션을 개발할 수 있습니다.
