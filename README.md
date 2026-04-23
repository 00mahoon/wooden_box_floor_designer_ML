# Wooden Box Floor Designer v2
### ML-Based Floor Structure Predictor with Center of Gravity Support

---

## Input Parameters

| Variable | Unit | Description |
|----------|------|-------------|
| `weight_kg` | kg | Total cargo weight |
| `width_mm` | mm | Box interior width (lumber span direction) |
| `length_mm` | mm | Box interior length (lumber placement direction) |
| `height_mm` | mm | Box interior height |
| `cog_x_ratio` | 0.0 ~ 1.0 | Center of gravity X position (0=left edge, 0.5=center, 1=right edge) |
| `cog_y_ratio` | 0.0 ~ 1.0 | Center of gravity Y position (0=front, 0.5=center, 1=back) |

## Output Parameters

| Variable | Example | Description |
|----------|---------|-------------|
| `lumber_thickness_mm` | 75 | Lumber thickness (rounded up to stock size) |
| `lumber_count` | 6 | Number of lumber beams |
| `lumber_spacings_mm` | [200, 250, 350, 400, 250] | List of spacing between beams (non-uniform) |
| `plywood_thickness_mm` | 18 | Plywood thickness (rounded up to stock size) |
| `beam_positions_mm` | [0, 200, 450, ...] | Lumber positions (from left edge) |
| `max_beam_load_kg` | 2,400 | Load on the most heavily loaded beam |
| `uniform_spacing` | False | Whether spacing is uniform or non-uniform |

---

## Why Center of Gravity Matters

When the center of gravity deviates from the center, the load distribution on beams becomes **uneven**.

```
Center of Gravity at Center (cog_x=0.5):

  ██────────────────────────────────██
  Beam A                          Beam B
  Load: 50%                       Load: 50%
  → Uniform spacing, equal thickness


Center of Gravity Left-Biased (cog_x=0.2):

  ██──────────████──────────────────██
  Beam A      Beam B (added)      Beam C
  Load: 15%   Load: 65%           Load: 20%
  → Non-uniform spacing, denser on left
```

When the center of gravity is off-center, the nearest beam receives 60-70% of the total load.
Since thickness is determined based on this single beam, greater deviation requires thicker lumber.

---

## System Architecture

```
[INPUT] weight, W×L×H, cog_x, cog_y
       │
       ▼
┌─────────────────────────────────┐
│  LAYER 1: Physics Engine        │
│  distribute_load_to_beams()     │  CoG-based load distribution to beams
│  design_critical_beam()         │  Max load beam → required thickness
│  design_plywood()               │  Max spacing → plywood thickness
│                                 │
│  Core formulas:                 │
│  M = P×L/4  (point load, conservative) │
│  h = √(6M / σ_allow / b)       │
│  Safety Factor = 3.0x          │
└──────────┬──────────────────────┘
           │ Generates 6,000 labels
           ▼
┌─────────────────────────────────┐
│  LAYER 2: ML Model              │
│  GradientBoosting (6 outputs)   │  Pattern learning + generalization
│  + 13 features (CoG derivatives)│
└──────────┬──────────────────────┘
           │
           ▼
┌─────────────────────────────────┐
│  LAYER 3: Post-processing       │
│  snap_to_stock()                │  Round up to stock sizes
│  Physics minimum re-validation  │  Use physics value if ML < physics
│  distribute_load_to_beams()     │  Recalculate actual placement
└──────────┬──────────────────────┘
           │
           ▼
[OUTPUT] Thickness / Count / Spacing list / Plywood thickness / Positions / Material cost
```

---

## Model Performance (20% Test Set)

| Output | MAE | R² |
|--------|-----|-----|
| Lumber thickness | 0.70 mm | 0.9966 |
| Lumber count | 0.45 pcs | 0.9281 |
| Max spacing | 24.15 mm | 0.9975 |
| Min spacing | 23.81 mm | 0.9973 |
| Mean spacing | 23.42 mm | 0.9975 |
| Plywood thickness | 0.27 mm | 0.9760 |

---

## Data Distribution

```
Weight: 50 ~ 80,000 kg (log-uniform)

Center of gravity distribution:
  60% → Center ±15%  (well-balanced equipment)
  25% → Center ±35%  (motors, asymmetric components)
  15% → Center ±45%  (helicopters, extreme deviation)
```

---

## Usage

### Installation
```bash
pip install numpy pandas scikit-learn joblib
```

### Training + Demo Execution
```bash
python wooden_box_floor_designer_v2.py
```

### Direct Use in Code
```python
import joblib
from wooden_box_floor_designer_v2 import predict, estimate_cost

model  = joblib.load("floor_model_v2.pkl")
scaler = joblib.load("floor_scaler_v2.pkl")

# Helicopter component — center of gravity at 20% from left
result = predict(
    model, scaler,
    weight_kg  = 12000,
    width_mm   = 3200,
    length_mm  = 5000,
    height_mm  = 2500,
    cog_x_ratio= 0.20,   # Left-biased
    cog_y_ratio= 0.45,
)

print(result["lumber_thickness_mm"])   # → 100
print(result["lumber_count"])          # → 7
print(result["lumber_spacings_mm"])    # → [250, 300, 400, 500, 600, 650]
print(result["uniform_spacing"])       # → False (non-uniform spacing)
print(result["max_beam_load_kg"])      # → 8,400 (beam under CoG)

cost = estimate_cost(result, 3200, 5000)
print(f"₩{cost['total_cost_krw']:,}") # → ₩368,000
```

### ASCII Cross-Section Output
```python
from wooden_box_floor_designer_v2 import visualize_floor
visualize_floor(result, width_mm=3200, label="Helicopter Component")

# Output:
# Helicopter Component
# |-█──▼──█───█──────█────────█──────────█──────────────█|
# L──────────────────────────────────────────────────────R
# (█=lumber  ▼=center of gravity  width=3200mm)
```

---

## Real Data Integration

If you have existing design data CSV, it can be immediately integrated:

```python
df = pd.read_csv("actual_design_data.csv")
# Columns: weight_kg, width_mm, length_mm, height_mm,
#          cog_x_ratio, cog_y_ratio,
#          lumber_thickness_mm, lumber_count,
#          lumber_spacing_max_mm, lumber_spacing_min_mm, lumber_spacing_mean_mm,
#          plywood_thickness_mm

# Add derived features
df["floor_area_m2"]       = (df.width_mm * df.length_mm) / 1e6
df["weight_per_area"]     = df.weight_kg / df.floor_area_m2
df["log_weight"]          = np.log(df.weight_kg)
df["span_ratio"]          = df.width_mm / df.length_mm
df["cog_x_offset"]        = abs(df.cog_x_ratio - 0.5)
df["cog_y_offset"]        = abs(df.cog_y_ratio - 0.5)
df["cog_combined_offset"] = np.sqrt(df.cog_x_offset**2 + df.cog_y_offset**2)

model, scaler, metrics = train_model(df)
```

The more real data available, the better it learns **company-specific design practices** (material preferences, empirical rules, safety margins).

---

## Stock Sizes

| Material | Available sizes (mm) |
|----------|---------------------|
| Lumber thickness | 30, 40, 50, 60, 75, 90, 100 |
| Plywood thickness | 9, 12, 15, 18, 21, 24 |

Predictions are always **rounded up to the next larger size** — never rounded down.

---

## Generated Files

```
wooden_box_floor_designer_v2.py  ← Main script
floor_model_v2.pkl               ← Trained model
floor_scaler_v2.pkl              ← Feature scaler
floor_training_data_v2.csv       ← Training data (6,000 rows)
```

---

## Dependencies

```
numpy>=1.24
pandas>=2.0
scikit-learn>=1.3
joblib>=1.3
```

## License
MIT
