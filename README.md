
# 🔎 FOOD DETECTIVE

### AI 식품 정보 분석 및 웹서비스

> 데이터 분석과 인공지능을 활용한 식품 정보 조사 및
> LLM Agent 기반 자동 댓글 답변 서비스

---

## 1. Project Overview

FOOD DETECTIVE는 식품의 영양성분, 식품 기원,
음식 이미지, 식품 회수 기록을 종합적으로 분석하고,
사용자의 식품 관련 질문에 답변하는 AI 서비스입니다.

정형 데이터 분석, 머신러닝, 딥러닝,
객체 탐지, RAG 및 LLM Agent를 하나의 서비스로
통합하는 것을 목표로 개발하였습니다.

### Project Objectives

- 실제 식품 데이터를 활용한 탐색적 데이터 분석
- 머신러닝 모델 6종의 성능 비교 및 최적 모델 선정
- 사전 학습된 ResNet-18 기반 음식 이미지 분류
- YOLOv8n 기반 음식 및 식기 객체 탐지
- LangChain 기반 RAG 시스템 구축
- Gemini 기반 도구 호출형 AI Agent 구현
- 비동기 Webhook 기반 자동 댓글 답변 서비스
- FastAPI 및 Streamlit 기반 웹 서비스 구축
- Docker 기반 Linux CPU 실행 환경 구성

---

## 2. Tech Stack

| Category | Technology |
|---|---|
| Language | Python 3.13 |
| Data Analysis | NumPy, Pandas, SciPy |
| Visualization | Matplotlib, Plotly |
| Machine Learning | Scikit-learn, XGBoost |
| Deep Learning | PyTorch, Torchvision |
| Image Classification | ResNet-18 |
| Object Detection | YOLOv8n |
| LLM | Google Gemini |
| Agent Framework | LangChain |
| Embedding | Multilingual E5-small |
| Retrieval | BM25, Dense Vector Retrieval |
| Vector Database | ChromaDB |
| Backend | FastAPI |
| Frontend | Streamlit |
| Database | SQLite |
| Container | Docker, Docker Compose |
| Version Control | Git, GitHub |

---

## 3. System Architecture

```mermaid
flowchart TD

    U[User] --> UI[Streamlit Frontend]

    SNS[Comment / Webhook Client] --> WH[Async Webhook]

    UI --> API[FastAPI Backend]

    API --> SEC[Security Middleware]

    SEC --> AGENT[Gemini AI Agent]
    SEC --> ML[ML Prediction]
    SEC --> CNN[ResNet-18]
    SEC --> YOLO[YOLOv8n]
    SEC --> USDA[USDA Nutrition Lookup]
    SEC --> RECALL[Food Recall Lookup]

    AGENT --> TOOLS[Food Investigation Tools]

    TOOLS --> ML
    TOOLS --> USDA
    TOOLS --> RECALL
    TOOLS --> RAG[LangChain RAG]

    SEC --> RAG

    RAG --> BM25[BM25 Retrieval]
    RAG --> E5[E5 Dense Retrieval]

    BM25 --> KB[Knowledge Documents]
    E5 --> CHROMA[ChromaDB]

    WH --> DB[SQLite]
    WH --> BG[Background Tasks]

    BG --> AGENT
    BG --> DB
```

### Architecture Characteristics

- Frontend와 Backend의 역할 분리
- REST API 기반 서비스 통신
- 질문 의도에 따른 도구 선택 및 실행
- 로컬 머신러닝 및 딥러닝 모델 추론
- BM25 및 Dense Vector 검색 지원
- 비동기 댓글 처리 및 중복 요청 방지
- SQLite 기반 댓글 이력 및 설정 관리
- API 인증 및 요청 빈도 제한
- Docker 기반 독립 실행 환경

---

## 4. Dataset

### 4.1 USDA Food Nutrition Dataset

USDA 식품 영양성분 데이터를 사용하여
식품의 영양성분 분포와 식품 그룹 특성을 분석하였습니다.

| Item | Count |
|---|---:|
| Total Foods | 6,636 |
| Food Groups | 25 |
| Plant-Origin Proxy Samples | 1,857 |
| Animal-Origin Proxy Samples | 1,880 |
| ML Modeling Samples | 3,737 |
| Training Samples | 2,989 |
| Test Samples | 748 |
| Full Features | 15 |
| Basic Features | 5 |

주요 분석 항목:

- 영양성분별 분포
- 식품 그룹별 영양성분 차이
- 결측치 및 이상치
- 상관관계 및 다중공선성
- Feature Selection
- 데이터 누수 방지
- 그룹 기반 학습 및 테스트 데이터 분리

식품 기원 분류의 정답은 실제 원재료 검증 결과가
아닌 식품 그룹을 기반으로 정의한 Proxy Label입니다.

---

### 4.2 Food Safety Korea Dataset

식품안전나라 회수 식품 데이터를 활용하여
회수 제품 및 회수 사유를 분석하였습니다.

| Item | Value |
|---|---:|
| Recall Records | 399 |
| Recall Grade 1 | 139 |
| Recall Grade 2 | 77 |
| Recall Grade 3 | 173 |
| Voluntary Recall | 2 |
| Missing Grade | 8 |

주요 분석 항목:

- 회수 등급별 분포
- 회수 사유 분석
- 제품 및 제조사 정보 검색
- 날짜별 회수 기록
- 규칙 기반 회수 사유 분류

회수 데이터는 수집 시점의 스냅샷이며,
검색 결과가 없다는 사실이 제품의 안전성을
보장하지는 않습니다.

---

### 4.3 Food-101 Dataset

Food-101 데이터셋을 사용하여
음식 이미지 분류 모델을 구축하였습니다.

| Item | Count |
|---|---:|
| Original Images | 101,000 |
| Food Classes | 101 |
| Training Images | 60,592 |
| Validation Images | 15,148 |
| Independent Test Images | 25,250 |
| Removed Training Duplicates | 10 |

학습, 검증 및 테스트 데이터 간
동일 이미지 중복 여부를 검사하였습니다.

이미지 모델의 실험 및 서비스 검증에는
기존 Food-101 데이터셋을 사용하였습니다.

별도의 외부 인터넷 이미지 평가 데이터셋은
추가로 수집하지 않았습니다.

---

## 5. Exploratory Data Analysis

프로젝트의 EDA 및 모델링 과정은
`notebooks/` 디렉터리에 저장되어 있습니다.

### Nutrition Data

- Descriptive Statistics
- Missing Value Analysis
- Nutrient Distribution
- Correlation Analysis
- Food Group Comparison
- Multicollinearity Analysis

### Recall Data

- Recall Grade Distribution
- Recall Reason Analysis
- Temporal Analysis
- Manufacturer and Product Analysis

### Food-101

- Class Distribution
- Image Resolution Analysis
- Image Format Validation
- Duplicate Image Detection
- Training / Validation / Test Split

---

## 6. Machine Learning

### 6.1 Compared Models

다음 6종의 머신러닝 모델을 비교하였습니다.

1. K-Nearest Neighbors
2. Logistic Regression
3. Gaussian Naive Bayes
4. Decision Tree
5. Random Forest
6. XGBoost

각 모델은 Basic Feature와 Full Feature를 사용하여
총 12개의 모델 구성을 비교하였습니다.

### 6.2 Evaluation Metrics

- Recall
- Precision
- F1-score
- AUROC
- PR-AUC
- Accuracy

그룹 기반 교차 검증과 하이퍼파라미터 튜닝을
수행한 후 독립 테스트 데이터로 최종 평가하였습니다.

### 6.3 Selected Models

| Mode | Selected Model | Features |
|---|---|---:|
| Basic | Logistic Regression | 5 |
| Full | Random Forest | 15 |

Basic 모델은 적은 입력 변수와 해석 가능성을,
Full 모델은 분류 성능을 고려하여 선정하였습니다.

### 6.4 Independent Test Results

| Metric | Basic LR | Full RF |
|---|---:|---:|
| Accuracy | 0.9545 | 0.9826 |
| Precision | 0.9698 | 0.9892 |
| Recall | 0.9388 | 0.9761 |
| F1-score | 0.9541 | 0.9826 |
| AUROC | 0.9887 | 0.9992 |
| PR-AUC | 0.9910 | 0.9992 |

상세 모델 비교 및 튜닝 결과는
`models/` 디렉터리의 평가 자료와
Streamlit 모델 성능 보고서에서 확인할 수 있습니다.

### 6.5 Limitations

- 식품 그룹 기반 Proxy Label 사용
- 영양성분 간 다중공선성 존재
- 모델 확률의 별도 Calibration 미적용
- 실제 원재료 및 혼합 식품에 대한 일반화 한계

본 모델은 비건 인증, 알레르기 판정 또는
식품 원재료 인증을 대체하지 않습니다.

---

## 7. Deep Learning - ResNet-18

ImageNet으로 사전 학습된 ResNet-18을 기반으로
Food-101 음식 분류 모델을 구축하였습니다.

### Training Strategy

- Transfer Learning
- Frozen Backbone Training
- Partial Fine-tuning
- Independent Test Evaluation
- Temperature Scaling
- Confidence Threshold

### Independent Test Results

| Metric | Result |
|---|---:|
| Test Samples | 25,250 |
| Accuracy | 0.7541 |
| Macro F1 | 0.7530 |
| Macro AUROC | 0.9926 |
| Macro PR-AUC | 0.8288 |
| Top-3 Accuracy | 0.8919 |
| Top-5 Accuracy | 0.9286 |

### Confidence Calibration

| Item | Result |
|---|---:|
| Temperature | 1.4375 |
| Confidence Threshold | 0.61 |
| ECE Before Calibration | 0.0692 |
| ECE After Calibration | 0.0236 |
| Selective Accuracy | 0.9138 |
| Coverage | 0.6683 |

낮은 신뢰도의 이미지에 대해서는
불확실성 안내를 제공하도록 구현하였습니다.

Selective Accuracy는 신뢰도 임계값을 통과한
이미지에 대한 정확도이며 전체 정확도와는 다릅니다.

---

## 8. Object Detection - YOLOv8n

COCO 데이터셋으로 사전 학습된 YOLOv8n을 사용하여
이미지 속 음식 및 식기 객체를 탐지합니다.

### Detection Configuration

| Item | Value |
|---|---|
| Model | YOLOv8n |
| Device | CPU |
| Image Size | 640 |
| Confidence Threshold | 0.25 |
| IoU Threshold | 0.45 |
| COCO Classes | 80 |
| Food Classes | 10 |
| Related Container / Utensil Classes | 7 |

### Evaluation Results

| Item | Result |
|---|---:|
| Supported-Class Images | 40 |
| Unsupported-Class Images | 40 |
| Expected-Class Hits | 33 / 40 |
| Image-Level Hit Rate | 82.50% |

Blur, Brightness, Low Resolution 및
Occlusion 조건에서 강건성을 추가 평가하였습니다.

별도의 Bounding Box 정답 데이터가 없으므로
Image-Level Hit Rate를 평가 지표로 사용하였습니다.

해당 수치는 Bounding Box Recall 또는 mAP와
동일한 의미가 아닙니다.

---

## 9. Retrieval-Augmented Generation

LangChain을 기반으로 USDA 영양성분,
식품 회수 기록 및 프로젝트 지식 문서를 통합한
RAG 시스템을 구축하였습니다.

### Knowledge Base

| Source | Chunks |
|---|---:|
| USDA Nutrition | 21,480 |
| Food Recall | 399 |
| Project Knowledge | 127 |
| Total | 22,006 |

### Retrieval Methods

- BM25 Keyword Retrieval
- Query Expansion
- Parent Document Retrieval
- Multilingual E5-small
- Dense Vector Retrieval
- ChromaDB

검색 방법 비교 실험을 통해
BM25 Expanded 검색을 기본 검색기로 선정하였습니다.

Dense Vector Retrieval도 선택적으로 사용할 수 있습니다.

### Held-out Retrieval Evaluation

| Metric | BM25 Expanded |
|---|---:|
| Recall@5 | 0.7611 |
| Hit Rate@5 | 0.8095 |
| nDCG@5 | 0.7500 |
| MRR@5 | 0.7519 |

평가 질문은 개발 및 독립 테스트 집합으로
분리하여 검색 방법 선정에 활용하였습니다.

평가 데이터의 사람 검수는 추가로 필요합니다.

### Answer Generation

- Google Gemini
- Grounded Context
- Source Citations
- Citation Validation
- Insufficient Evidence Handling
- Source-based Answer Rendering

자동 검증 결과는 답변 정확도 또는
환각 발생률을 직접적으로 의미하지 않습니다.

---

## 10. AI Agent

Gemini와 LangChain을 활용하여
질문 의도에 적합한 도구를 실행하는 AI Agent를
구현하였습니다.

### Available Tools

| Tool | Description |
|---|---|
| lookup_nutrition | 식품 검색 |
| get_nutrition_details | 상세 영양성분 조회 |
| search_food_recalls | 회수 식품 검색 |
| predict_food_origin | 식품 기원 분석 |
| get_model_metadata | 모델 정보 조회 |
| rag_search | 지식 검색 및 근거 기반 답변 |

### Agent Workflow

```mermaid
flowchart TD

    Q[User Question] --> I[Intent Classification]

    I --> T[Tool Selection]

    T --> E[Tool Execution]

    E --> V[Result Validation]

    V --> A[Answer Generation]

    A --> R[Final Response]
```

도구 호출 횟수와 Agent 실행 횟수를 제한하여
무제한 반복 실행을 방지하도록 구성하였습니다.

---

## 11. Automated Comment Reply Service

Webhook으로 댓글을 접수하고
AI Agent를 사용하여 답변을 생성합니다.

### Processing Workflow

```mermaid
sequenceDiagram

    participant C as Client
    participant A as FastAPI
    participant D as SQLite
    participant B as Background Task
    participant G as Gemini Agent

    C->>A: POST /webhook/comment

    A->>A: Authentication

    A->>D: Save Pending Comment

    A-->>C: HTTP 202 Accepted

    A->>B: Start Background Processing

    B->>D: Update Processing Status

    B->>G: Generate Reply

    G-->>B: Answer

    B->>D: Save Completed Reply

    C->>A: Request Comment Status

    A->>D: Read Stored Result

    A-->>C: Reply and Status
```

### Implemented Features

- Webhook Token Authentication
- HTTP 202 Accepted
- Background Task Processing
- Persistent Comment History
- Duplicate Comment Prevention
- Processing Status Management
- Failed Comment Retry
- Auto Reply ON / OFF
- Reply Tone Settings
- Reply Export
- SQLite Persistent Storage

### Comment Processing States

| Status | Description |
|---|---|
| pending | 댓글 접수 |
| processing | AI 답변 생성 중 |
| completed | 답변 생성 완료 |
| failed | 처리 실패 |
| skipped | 자동 답변 비활성화 |

### Async Webhook Benchmark

| Metric | Result |
|---|---:|
| Sample Count | 1 |
| HTTP Status | 202 |
| Reception Latency | 46.019 ms |
| Processing Latency | 3,028.570 ms |
| End-to-End Latency | 3,358.769 ms |
| Duplicate Request Latency | 36.597 ms |

중복 요청 발생 시 기존 답변이 보존되는 것을
확인하였습니다.

위 측정 결과는 단일 요청에 대한 로컬 벤치마크이며
전체 서비스 평균 성능을 의미하지 않습니다.

현재 서비스는 댓글 답변을 생성하고 관리하며,
외부 SNS에 직접 게시하는 기능은 구현 범위에
포함하지 않습니다.

---

## 12. Web Application

Streamlit 기반 사용자 인터페이스를 구현하였습니다.

| Page | Feature |
|---|---|
| Home | 프로젝트 및 서비스 현황 |
| AI 조사관 | Gemini Agent |
| 영양성분 조사 | USDA 영양성분 검색 |
| 식품 기원 분석 | ML 모델 추론 |
| 이미지 조사 | CNN 및 YOLO |
| 식품 회수 조회 | 식품 회수 기록 검색 |
| 지식 자료실 | RAG 기반 질의응답 |
| 자동 댓글 답변 | Webhook 및 댓글 관리 |
| 모델 성능 보고서 | 모델 평가 및 비교 |

---

## 13. REST API

FastAPI 기반 REST API를 구현하였습니다.

| Item | Count |
|---|---:|
| API Paths | 21 |
| HTTP Operations | 22 |

### Major Endpoints

| Method | Endpoint |
|---|---|
| GET | /health |
| GET | /openapi.json |
| POST | /api/v1/agent/query |
| POST | /api/v1/rag/query |
| POST | /webhook/comment |
| GET | /api/comments |
| GET | /api/comments/statistics |
| GET | /api/comments/{comment_id} |
| POST | /api/comments/{comment_id}/retry |
| GET | /api/settings |
| PATCH | /api/settings |

전체 API 명세는 FastAPI Swagger UI를
통해 확인할 수 있습니다.

기존 동기 Webhook은 호환성을 위해 보존하되
기본 실행 환경에서는 비활성화됩니다.

---

## 14. Security

### Implemented Security Features

- Environment Variable-based Secret Management
- Webhook Token Authentication
- Constant-time Token Comparison
- API Request Validation
- Parameterized SQL Queries
- Image Upload Size Limitation
- Image Pixel Count Limitation
- Sliding Window Rate Limiting
- Concurrent Request Protection
- Duplicate Comment Prevention
- Sensitive Response Cache Control
- Non-root Docker User
- Disabled Legacy Webhook by Default

### Rate Limiting

| Category | Requests |
|---|---:|
| AI Endpoint per Client | 5 / minute |
| Global AI Requests | 10 / minute |
| Global AI Requests | 60 / hour |
| Global AI Requests | 100 / 24 hours |

요청 제한은 단일 프로세스의 메모리를 기반으로
동작합니다.

서버 재시작 시 제한 기록이 초기화되며
실제 Gemini API 호출량이나 비용을 직접적으로
제한하는 기능은 아닙니다.

---

## 15. Testing and Validation

프로젝트의 데이터 처리, 모델 로딩, 검색,
API 및 보안 기능을 자동화 테스트로 검증하였습니다.

### Confirmed Offline Test Results

| Item | Result |
|---|---:|
| Test Modules | 29 |
| Passed | 29 |
| Failed | 0 |
| Timeout | 0 |
| Pass Rate | 100% |
| Total Execution Time | 273.1219 seconds |

이후 배포 필수 파일 검증 모듈을 추가하여
전체 테스트 구성을 확장하였습니다.

위 표는 저장된 결과가 확인된 29개 테스트
실행 시점을 기준으로 작성하였습니다.

Live Gemini 테스트는 오프라인 통합 테스트와
별도로 구분합니다.

### Test Categories

- Project Structure
- Artifact Integrity
- Nutrition Service
- Recall Service
- ML Model Reproduction
- CNN Preprocessing Reproduction
- YOLO Detection
- BM25 Retrieval Reproduction
- RAG Artifact Validation
- Dense Vector Retrieval
- AI Agent
- FastAPI Integration
- Webhook Integration
- SQLite Comment Management
- Security Middleware
- Rate Limiting
- Deployment Artifact Validation

---

## 16. Project Structure

```text
Food-Detective/
├── backend/
│   ├── agents/
│   ├── core/
│   ├── routers/
│   ├── schemas/
│   ├── services/
│   ├── storage/
│   └── main.py
├── frontend/
│   ├── components/
│   ├── pages/
│   ├── api_client.py
│   └── app.py
├── notebooks/
├── models/
├── documents/
├── vectorstore/
├── data/
│   ├── raw/
│   ├── processed/
│   └── runtime/
├── tests/
├── .streamlit/
├── .env.example
├── .gitignore
├── .dockerignore
├── requirements-docker.txt
├── Dockerfile
├── docker-compose.yml
└── README.md
```

대용량 모델 가중치, 원본 데이터, 전처리 데이터,
벡터 저장소 및 실제 비밀키는 GitHub 저장소에
포함하지 않습니다.

---

## 17. Installation and Execution

### 17.1 Clone Repository

```bash
git clone <GITHUB_REPOSITORY_URL>

cd Food-Detective
```

### 17.2 Environment Variables

`.env.example`을 참고하여
프로젝트 최상위에 `.env` 파일을 생성합니다.

```dotenv
GEMINI_API_KEY=
FOOD_SAFETY_API_KEY=
GEMINI_MODEL=
WEBHOOK_SECRET=

FOOD_DETECTIVE_RATE_LIMIT_ENABLED=true
FOOD_DETECTIVE_LEGACY_WEBHOOK_ENABLED=false
```

실제 API Key 및 Webhook Secret은
GitHub에 업로드하지 않습니다.

### 17.3 Local Development

필요한 Python 패키지와 모델 및 데이터
아티팩트가 준비되어 있어야 합니다.

Backend:

```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Frontend:

```bash
python -m streamlit run frontend/app.py
```

### 17.4 Offline Tests

```bash
python -m tests.run_all_tests
```

테스트 실행에는 필요한 모델 및 데이터
아티팩트가 준비되어 있어야 합니다.

---

## 18. Docker Deployment

### Docker Runtime

| Item | Value |
|---|---|
| Image | food-detective:1.0.0 |
| OS | Linux |
| Architecture | amd64 |
| Python | 3.13 |
| PyTorch | 2.14.1+cpu |
| Torchvision | 0.29.1+cpu |
| Runtime User | appuser |
| FastAPI Workers | 1 |
| Database | SQLite Persistent Volume |

최초 성공한 Docker 이미지의 Content Size는
약 1.79GB입니다.

### Build from Complete Local Project

```bash
docker compose build backend

docker compose up -d --no-build
```

Docker 빌드를 위해서는 GitHub에서 제외된 모델,
전처리 데이터, 지식 문서 및 벡터 저장소가
로컬 프로젝트에 준비되어 있어야 합니다.

GitHub 저장소만 복제한 상태에서는
전체 Docker 이미지를 바로 재빌드할 수 없습니다.

### Service URLs

| Service | Local Docker URL |
|---|---|
| Streamlit | http://127.0.0.1:8502 |
| FastAPI | http://127.0.0.1:8001 |
| Swagger UI | http://127.0.0.1:8001/docs |
| Health Check | http://127.0.0.1:8001/health |

### Stop Services

```bash
docker compose down
```

SQLite 영구 저장 Volume을 유지하기 위해
일반적인 종료 시 `-v` 옵션을 사용하지 않습니다.

### Deployment Links

| Resource | URL |
|---|---|
| GitHub Repository | To be updated |
| Docker Registry | To be updated |
| Public Web Application | To be updated |

---

## 19. Limitations and Future Work

- 식품 기원 Proxy Label의 한계
- 복합 식품 및 혼합 원재료 분석 한계
- Food-101 외 이미지에 대한 일반화 평가 부족
- YOLO COCO 클래스 지원 범위 제한
- Bounding Box 기반 정량 평가 부족
- 식품 회수 데이터의 최신성 제한
- RAG 평가 질문 및 생성 답변의 사람 검수 필요
- LLM API 할당량 및 네트워크 의존성
- 단일 프로세스 Rate Limiting
- SQLite 기반 단일 서버 운영
- 외부 SNS 직접 답변 게시 미구현

FOOD DETECTIVE는 교육 및 연구를 목적으로
개발한 식품 정보 조사 보조 서비스입니다.

식품 안전성, 알레르기, 질병 또는 영양 치료에
대한 전문적인 판단을 대체하지 않습니다.

---

## 20. References

- USDA FoodData Central
  - https://fdc.nal.usda.gov/

- 식품안전나라
  - https://www.foodsafetykorea.go.kr/

- Food-101 Dataset
  - https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/

- PyTorch
  - https://pytorch.org/

- Scikit-learn
  - https://scikit-learn.org/

- Ultralytics
  - https://docs.ultralytics.com/

- Google Gemini API
  - https://ai.google.dev/

- LangChain
  - https://docs.langchain.com/

- Multilingual E5-small
  - https://huggingface.co/intfloat/multilingual-e5-small

- ChromaDB
  - https://docs.trychroma.com/

- FastAPI
  - https://fastapi.tiangolo.com/

- Streamlit
  - https://streamlit.io/

- Docker
  - https://docs.docker.com/

### Third-party Licenses

외부 데이터셋 및 사전 학습 모델의
권리는 각 제공자에게 있습니다.

외부 데이터와 모델의 사용 및 재배포에는
해당 데이터셋과 모델의 라이선스 조건이 적용됩니다.

---

## 21. Project Information

**Project Name:** FOOD DETECTIVE

**Project Type:** AI / Data Science Term Project

**Main Topic:** LLM Agent-based Automated Comment
Reply and Food Investigation Service

**Development Environment:**
Windows, Python, Intel XPU

**Deployment Environment:**
Docker, Linux, CPU

---

**FOOD DETECTIVE — Investigating Food with Data and AI**
