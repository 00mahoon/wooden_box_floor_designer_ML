# Wooden Box Floor Designer v2
### ML-Based Floor Structure Predictor with Center of Gravity Support

---

## 입력값

| 변수 | 단위 | 설명 |
|------|------|------|
| `weight_kg` | kg | 화물 총 무게 |
| `width_mm` | mm | 박스 내부 폭 (각목 스팬 방향) |
| `length_mm` | mm | 박스 내부 길이 (각목 놓이는 방향) |
| `height_mm` | mm | 박스 내부 높이 |
| `cog_x_ratio` | 0.0 ~ 1.0 | 무게중심 X위치 (0=좌측끝, 0.5=중앙, 1=우측끝) |
| `cog_y_ratio` | 0.0 ~ 1.0 | 무게중심 Y위치 (0=앞, 0.5=중앙, 1=뒤) |

## 출력값

| 변수 | 예시 | 설명 |
|------|------|------|
| `lumber_thickness_mm` | 75 | 각목 두께 (재고 규격으로 올림) |
| `lumber_count` | 6 | 각목 개수 |
| `lumber_spacings_mm` | [200, 250, 350, 400, 250] | 각목 간 간격 리스트 (비균등) |
| `plywood_thickness_mm` | 18 | 합판 두께 (재고 규격으로 올림) |
| `beam_positions_mm` | [0, 200, 450, ...] | 각목 위치 (좌측 기준) |
| `max_beam_load_kg` | 2,400 | 가장 하중 많이 받는 각목의 하중 |
| `uniform_spacing` | False | 균등/비균등 배치 여부 |

---

## 무게중심이 왜 중요한가

무게중심이 중앙에서 벗어나면 각목에 걸리는 하중이 **불균등**해집니다.

```
무게중심 중앙 (cog_x=0.5):

  ██────────────────────────────────██
  각목A                           각목B
  하중: 50%                       하중: 50%
  → 균등 배치, 동일 두께


무게중심 좌측 편중 (cog_x=0.2):

  ██──────────████──────────────────██
  각목A       각목B(추가)           각목C
  하중: 15%   하중: 65%             하중: 20%
  → 비균등 배치, 좌측 촘촘하게
```

무게중심 편중 시 가장 가까운 각목이 전체 하중의 60~70%를 받습니다.
이 각목 하나를 기준으로 두께를 결정하기 때문에 편중이 클수록 두꺼운 각목이 필요합니다.

---

## 작동 구조

```
[입력] weight, W×L×H, cog_x, cog_y
       │
       ▼
┌─────────────────────────────────┐
│  LAYER 1: 물리 엔진             │
│  distribute_load_to_beams()     │  무게중심 기반 각목별 하중 분배
│  design_critical_beam()         │  최대하중 각목 → 필요 두께 계산
│  design_plywood()               │  최대 간격 → 합판 두께 계산
│                                 │
│  핵심 공식:                     │
│  M = P×L/4  (점하중, 보수적)   │
│  h = √(6M / σ_allow / b)       │
│  Safety Factor = 3.0x          │
└──────────┬──────────────────────┘
           │ 6,000개 레이블 생성
           ▼
┌─────────────────────────────────┐
│  LAYER 2: ML 모델               │
│  GradientBoosting (6 outputs)   │  패턴 학습 + 일반화
│  + 13개 피처 (CoG 파생 포함)   │
└──────────┬──────────────────────┘
           │
           ▼
┌─────────────────────────────────┐
│  LAYER 3: 후처리                │
│  snap_to_stock()                │  재고 규격으로 올림
│  물리 최솟값 재검증             │  ML < 물리값이면 물리값 사용
│  distribute_load_to_beams()     │  실제 배치 위치 재계산
└──────────┬──────────────────────┘
           │
           ▼
[출력] 두께 / 개수 / 간격 리스트 / 합판두께 / 위치 / 재료비
```

---

## 모델 성능 (테스트셋 20%)

| 출력 | MAE | R² |
|------|-----|-----|
| 각목 두께 | 0.70 mm | 0.9966 |
| 각목 개수 | 0.45 개 | 0.9281 |
| 최대 간격 | 24.15 mm | 0.9975 |
| 최소 간격 | 23.81 mm | 0.9973 |
| 평균 간격 | 23.42 mm | 0.9975 |
| 합판 두께 | 0.27 mm | 0.9760 |

---

## 데이터 분포

```
무게: 50 ~ 80,000 kg (log-uniform)

무게중심 분포:
  60% → 중앙 ±15%  (잘 잡힌 장비)
  25% → 중앙 ±35%  (모터, 비대칭 부품)
  15% → 중앙 ±45%  (헬리콥터, 극단 편중)
```

---

## 사용법

### 설치
```bash
pip install numpy pandas scikit-learn joblib
```

### 학습 + 데모 실행
```bash
python wooden_box_floor_designer_v2.py
```

### 코드에서 직접 사용
```python
import joblib
from wooden_box_floor_designer_v2 import predict, estimate_cost

model  = joblib.load("floor_model_v2.pkl")
scaler = joblib.load("floor_scaler_v2.pkl")

# 헬리콥터 부품 — 무게중심 좌측 20% 위치
result = predict(
    model, scaler,
    weight_kg  = 12000,
    width_mm   = 3200,
    length_mm  = 5000,
    height_mm  = 2500,
    cog_x_ratio= 0.20,   # 좌측 편중
    cog_y_ratio= 0.45,
)

print(result["lumber_thickness_mm"])   # → 100
print(result["lumber_count"])          # → 7
print(result["lumber_spacings_mm"])    # → [250, 300, 400, 500, 600, 650]
print(result["uniform_spacing"])       # → False (비균등 배치)
print(result["max_beam_load_kg"])      # → 8,400 (CoG 아래 각목)

cost = estimate_cost(result, 3200, 5000)
print(f"₩{cost['total_cost_krw']:,}") # → ₩368,000
```

### ASCII 단면도 출력
```python
from wooden_box_floor_designer_v2 import visualize_floor
visualize_floor(result, width_mm=3200, label="헬리콥터 부품")

# 출력:
# 헬리콥터 부품
# |-█──▼──█───█──────█────────█──────────█──────────────█|
# L──────────────────────────────────────────────────────R
# (█=각목  ▼=무게중심  width=3200mm)
```

---

## 실데이터 연동

기존 설계 데이터 CSV가 있으면 즉시 교체 가능합니다:

```python
df = pd.read_csv("실제설계데이터.csv")
# 컬럼: weight_kg, width_mm, length_mm, height_mm,
#        cog_x_ratio, cog_y_ratio,
#        lumber_thickness_mm, lumber_count,
#        lumber_spacing_max_mm, lumber_spacing_min_mm, lumber_spacing_mean_mm,
#        plywood_thickness_mm

# 파생 피처 추가
df["floor_area_m2"]       = (df.width_mm * df.length_mm) / 1e6
df["weight_per_area"]     = df.weight_kg / df.floor_area_m2
df["log_weight"]          = np.log(df.weight_kg)
df["span_ratio"]          = df.width_mm / df.length_mm
df["cog_x_offset"]        = abs(df.cog_x_ratio - 0.5)
df["cog_y_offset"]        = abs(df.cog_y_ratio - 0.5)
df["cog_combined_offset"] = np.sqrt(df.cog_x_offset**2 + df.cog_y_offset**2)

model, scaler, metrics = train_model(df)
```

실데이터가 많을수록 **회사 고유의 설계 관행** (자재 선호도, 경험칙, 안전 마진)까지 학습합니다.

---

## 재고 규격

| 자재 | 사용 가능 규격 (mm) |
|------|-------------------|
| 각목 두께 | 30, 40, 50, 60, 75, 90, 100 |
| 합판 두께 | 9, 12, 15, 18, 21, 24 |

예측값은 항상 **다음 큰 규격으로 올림** — 절대 내림하지 않습니다.

---

## 생성 파일

```
wooden_box_floor_designer_v2.py  ← 메인 스크립트
floor_model_v2.pkl               ← 학습된 모델
floor_scaler_v2.pkl              ← 피처 스케일러
floor_training_data_v2.csv       ← 학습 데이터 (6,000행)
```

---

## 의존성

```
numpy>=1.24
pandas>=2.0
scikit-learn>=1.3
joblib>=1.3
```

## License
MIT
