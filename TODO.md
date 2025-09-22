# EfficientAD 구현을 위한 To-Do 리스트

이 문서는 `EfficientAD_Implementation_Design.md`에 명시된 설계를 기반으로 EfficientAD 프로젝트 구현을 위한 작업 항목들을 정의합니다.

## Phase 1: 프로젝트 기초 설정 (Project Foundation)

- [ ] **1.1. 디렉토리 구조 생성**: `efficient_ad_project`를 포함한 전체 디렉토리 구조를 생성합니다. (`configs`, `data`, `src`, `tools`, `results`)
- [ ] **1.2. 가상 환경 설정 및 의존성 설치**: `requirements.txt` 파일을 생성하고 `torch`, `anomalib[full]`, `opencv-python-headless`, `pyyaml`, `numpy`, `albumentations`를 명시한 후, 가상 환경에 설치합니다.
- [ ] **1.3. 기본 설정 파일 작성**: `configs/base_config.yaml` 파일을 생성하고, 설계 문서에 명시된 모든 파라미터 (model, data, trainer, normalization, optimization)를 포함하여 기본값을 설정합니다.
- [ ] **1.4. Git 저장소 초기화**: 프로젝트 루트에서 `git init`을 실행하고 초기 파일 구조를 커밋합니다.

## Phase 2: 데이터 파이프라인 구축 (Data Pipeline)

- [ ] **2.1. `DatasetProvider` 인터페이스 정의**: `src/data/provider.py`에 `get_train_loader()`와 `get_test_loader()` 메소드를 가진 추상 기본 클래스(ABC)를 정의합니다.
- [ ] **2.2. `RealDatasetProvider` 구현**: `provider.py`에 `DatasetProvider`를 상속받아 실제 파일 시스템의 이미지(`data.path`, `data.category` 기반)를 로드하는 클래스를 구현합니다. `anomalib`의 데이터 모듈을 활용할 수 있습니다.
- [ ] **2.3. `SyntheticDatasetProvider` 구현**: `src/data/synthetic.py`에 가상 데이터(예: 회색 사각형, 점/선이 추가된 비정상 이미지)를 동적으로 생성하는 로직을 구현하고, 이를 `provider.py`에서 `DatasetProvider` 인터페이스에 맞게 구현합니다.
- [ ] **2.4. 데이터 증강 적용**: `albumentations`를 사용하여 설정 파일에서 간단한 데이터 증강(예: Horizontal Flip)을 적용할 수 있는 로직을 추가합니다.

## Phase 3: 핵심 모델 아키텍처 구현 (Core Model Architecture)

- [ ] **3.1. 특징 추출기(PDN) 구현**: `src/models/efficient_ad.py`에 Teacher와 Student 네트워크를 구현합니다. `anomalib` 구현을 참조하여 사전 훈련된 `EfficientNet`을 백본으로 사용하고, 논문에 명시된 경량화된 구조를 따릅니다.
- [ ] **3.2. 오토인코더(Autoencoder) 구현**: `efficient_ad.py`에 교사의 특징 맵을 재구성하는 컨볼루션 기반 오토인코더를 구현합니다.
- [ ] **3.3. `AnomalyDetector` 클래스 구현**: `efficient_ad.py`에 Teacher, Student, Autoencoder를 멤버로 포함하는 메인 모델 클래스를 구현합니다. `forward` 메소드에서 데이터 흐름을 정의합니다.

## Phase 4: 훈련 로직 및 손실 함수 구현 (Training Logic & Loss Functions)

- [ ] **4.1. 손실 함수 모듈 생성**: `src/utils/loss.py` 파일을 생성합니다.
- [ ] **4.2. `Hard Feature Loss` 구현**: `loss.py`에 학생-교사 특징 맵 차이의 상위 분위수 값을 기반으로 손실을 계산하는 함수를 구현합니다.
- [ ] **4.3. `Pretraining Penalty` 구현**: `loss.py`에 ImageNette와 같은 외부 데이터셋 이미지에 대한 학생 네트워크 출력의 L2 norm을 계산하는 로직을 추가합니다.
- [ ] **4.4. `Lightning` 모델 래퍼 구현**: `src/models/lightning_model.py`에 `AnomalyDetector`를 감싸는 PyTorch Lightning 모듈을 구현합니다.
    - [ ] **4.4.1. `training_step` 구현**: `forward` 패스 후, `loss.py`의 손실 함수들을 호출하여 총 손실을 계산하고 역전파를 수행하는 로직을 작성합니다.
    - [ ] **4.4.2. `validation_step` 및 `test_step` 구현**: 추론 프로세스에 따라 이상 맵을 계산하고, `anomalib`의 메트릭(AUROC, AUPRO)을 사용하여 성능을 평가하는 로직을 작성합니다.
    - [ ] **4.4.3. 메모리 누수 방지**: 검증/테스트 스텝에서 메트릭 계산 후 `.reset()`을 호출하여 GPU 메모리 누수 문제를 해결합니다.

## Phase 5: 스크립트 및 실행 환경 구축 (Scripts & Execution Environment)

- [ ] **5.1. 훈련 스크립트 작성**: `tools/train.py`를 작성합니다.
    - [ ] `argparse`를 사용하여 `--config` 인자를 받습니다.
    - [ ] 설정 파일에 따라 `DatasetProvider`를 선택하고 데이터 로더를 생성합니다.
    - [ ] `Lightning` 모델을 인스턴스화합니다.
    - [ ] `pytorch_lightning.Trainer`를 설정하고 `trainer.fit()`을 호출하여 훈련을 시작합니다.
- [ ] **5.2. 추론 스크립트 작성**: `tools/inference.py`를 작성합니다.
    - [ ] `--model_path`, `--image_path`, `--output_path` 등의 인자를 받습니다.
    - [ ] 훈련된 모델 체크포인트를 로드합니다.
    - [ ] 입력 이미지에 대해 추론을 수행하고, 결과 이상 맵을 시각화하여 저장합니다.
- [ ] **5.3. 모델 내보내기 스크립트 작성**: `tools/export.py`를 작성하여, `anomalib`의 내보내기 기능을 호출하거나 직접 ONNX/OpenVINO 변환을 수행하는 로직을 구현합니다.

## Phase 6: 문서화 및 최종 검토 (Documentation & Final Review)

- [ ] **6.1. `README.md` 작성**: 프로젝트의 목적, 설치 방법, 훈련/추론/내보내기 명령어 사용법을 상세히 기술합니다.
- [ ] **6.2. 코드 주석 추가**: 각 함수와 클래스의 역할, 주요 로직에 대한 설명을 코드 내에 주석으로 추가합니다.
- [ ] **6.3. 최종 테스트**: MVTec AD 데이터셋의 한 카테고리(예: bottle)에 대해 전체 파이프라인(훈련-추론-내보내기)이 정상적으로 동작하는지 최종 검증합니다.
