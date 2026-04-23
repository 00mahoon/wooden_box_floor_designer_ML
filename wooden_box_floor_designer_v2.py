"""
Wooden Box Floor Designer v2 — with Center of Gravity
=======================================================
Predicts optimal floor structure for custom wooden export crates.

Inputs:
  - weight_kg          : total cargo weight
  - width_mm           : box interior width  (beam SPAN direction)
  - length_mm          : box interior length (beam RUN direction)
  - height_mm          : box interior height
  - cog_x_ratio        : CoG position along WIDTH  (0.0=left edge, 1.0=right edge, 0.5=center)
  - cog_y_ratio        : CoG position along LENGTH (0.0=front,     1.0=back,       0.5=center)

Outputs:
  - lumber_thickness_mm   : 각목 두께 (30/40/50/60/75/90/100mm)
  - lumber_count          : 각목 개수
  - lumber_spacings_mm    : 각목 간격 리스트 (비균등 가능)
  - plywood_thickness_mm  : 합판 두께 (9/12/15/18/21/24mm)

Key upgrade from v1:
  Non-uniform beam spacing driven by CoG offset.
  The beam directly under the CoG carries disproportionate load →
  neighboring beams are spaced tighter on the heavy side.

Engineering basis:
  - Simply supported beam, point load at CoG + distributed self-weight
  - Influence line method for load distribution to each beam
  - Pine lumber: E=10,000 MPa, σ_allow=8 MPa, safety factor 3.0x
  - Plywood: σ_allow=6 MPa, safety factor 3.0x
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import warnings
warnings.filterwarnings("ignore")


# ═══════════════════════════════════════════════════════
# 1. CONSTANTS
# ═══════════════════════════════════════════════════════

SAFETY_FACTOR        = 3.0
LUMBER_E             = 10_000        # MPa
LUMBER_ALLOW_STRESS  = 8.0           # MPa
PLYWOOD_ALLOW_STRESS = 6.0           # MPa
LUMBER_WIDTH         = 90            # mm (fixed face width)
G                    = 9.81          # m/s²

LUMBER_SIZES  = [30, 40, 50, 60, 75, 90, 100]   # mm, available stock
PLYWOOD_SIZES = [9, 12, 15, 18, 21, 24]          # mm, available stock


# ═══════════════════════════════════════════════════════
# 2. CORE PHYSICS: LOAD DISTRIBUTION WITH CoG
# ═══════════════════════════════════════════════════════

def distribute_load_to_beams(
    weight_kg: float,
    width_mm: float,
    n_beams: int,
    cog_x_ratio: float,
    spacing_type: str = "cog_weighted",
) -> tuple[list[float], list[float]]:
    """
    Calculate beam positions and load carried by each beam,
    accounting for CoG offset.

    Model:
      - CoG offset from center → unequal reactions at supports
      - Beams closer to CoG carry more load (influence line)
      - Beam positions are biased toward CoG side

    Args:
        weight_kg    : total cargo weight
        width_mm     : span across which beams are placed
        n_beams      : number of beams
        cog_x_ratio  : CoG position (0.0 ~ 1.0 along width)
        spacing_type : "uniform" or "cog_weighted"

    Returns:
        positions_mm : list of beam positions from left edge (mm)
        loads_n      : load carried by each beam (N)
    """
    P = weight_kg * G   # total force (N)
    W = width_mm        # span (mm)
    cog_x = cog_x_ratio * W   # CoG x-position (mm from left)

    if spacing_type == "uniform" or abs(cog_x_ratio - 0.5) < 0.05:
        # Uniform spacing when CoG is near center
        positions = np.linspace(0, W, n_beams).tolist()
    else:
        # Non-uniform: compress spacing on heavy side
        # Generate positions biased toward CoG
        # Strategy: use a warped linspace pulled toward cog_x
        raw = np.linspace(0, 1, n_beams)
        bias_strength = min(abs(cog_x_ratio - 0.5) * 2.5, 0.7)  # 0~0.7
        if cog_x_ratio < 0.5:
            # Heavy on left → compress left side
            warped = raw ** (1 + bias_strength)
        else:
            # Heavy on right → compress right side
            warped = 1 - (1 - raw) ** (1 + bias_strength)
        positions = (warped * W).tolist()

    # Load distribution via influence lines
    # Each beam's load = P × (distance to opposite neighbor) / total_span
    # Simplified: linear interpolation weight based on proximity to CoG
    loads = []
    for pos in positions:
        dist_to_cog = abs(pos - cog_x)
        # Weight inversely proportional to distance (closer = more load)
        proximity = max(W - dist_to_cog, W * 0.05)
        loads.append(proximity)

    # Normalize so sum of loads = P
    total_proximity = sum(loads)
    loads_n = [P * lp / total_proximity for lp in loads]

    return [round(p, 1) for p in positions], [round(l, 2) for l in loads_n]


def design_critical_beam(
    max_load_n: float,
    span_mm: float,
) -> int:
    """
    Design the most heavily loaded beam.
    Returns required lumber thickness (mm), snapped to stock.

    max_load_n : maximum load on any single beam (N)
    span_mm    : beam span = box width (mm)
    """
    b = LUMBER_WIDTH / 1000   # m
    L = span_mm / 1000        # m
    sigma = LUMBER_ALLOW_STRESS * 1e6 / SAFETY_FACTOR   # Pa

    # Treat as point load at midspan (conservative)
    M = max_load_n * L / 4   # Nm (P×L/4 for center point load)
    S_req = M / sigma         # m³
    h_req = (6 * S_req / b) ** 0.5 * 1000   # mm

    return next((s for s in LUMBER_SIZES if s >= h_req), LUMBER_SIZES[-1])


def design_plywood(
    weight_kg: float,
    width_mm: float,
    length_mm: float,
    max_spacing_mm: float,
) -> int:
    """Design plywood thickness based on maximum beam spacing."""
    P_total = weight_kg * G
    W = width_mm / 1000
    L = length_mm / 1000
    span = max_spacing_mm / 1000   # worst case: widest gap between beams

    q = P_total / (W * L)          # Pa (uniform pressure)
    sigma_ply = PLYWOOD_ALLOW_STRESS * 1e6 / SAFETY_FACTOR

    M_ply = q * span ** 2 / 8      # Nm per meter width
    S_ply = M_ply / sigma_ply
    h_ply = (6 * S_ply) ** 0.5 * 1000   # mm

    return next((s for s in PLYWOOD_SIZES if s >= h_ply), PLYWOOD_SIZES[-1])


def design_floor_physics(
    weight_kg: float,
    width_mm: float,
    length_mm: float,
    cog_x_ratio: float = 0.5,
    cog_y_ratio: float = 0.5,
) -> dict:
    """
    Full physics-based floor design with CoG.

    Returns complete floor specification.
    """
    best_result = None

    for n in range(2, 14):
        positions, loads = distribute_load_to_beams(
            weight_kg, width_mm, n, cog_x_ratio
        )

        # Design for the most loaded beam
        max_load = max(loads)
        lumber_t = design_critical_beam(max_load, width_mm)

        # Compute spacings between beams
        spacings = []
        for i in range(len(positions) - 1):
            spacings.append(round(positions[i+1] - positions[i], 1))

        max_spacing = max(spacings) if spacings else width_mm
        plywood_t = design_plywood(weight_kg, width_mm, length_mm, max_spacing)

        # CoG eccentricity feature
        cog_offset = abs(cog_x_ratio - 0.5)   # 0=centered, 0.5=extreme

        result = {
            "lumber_thickness_mm":  lumber_t,
            "lumber_count":         n,
            "lumber_spacings_mm":   spacings,
            "lumber_spacing_max_mm": int(max_spacing),
            "lumber_spacing_min_mm": int(min(spacings)) if spacings else 0,
            "lumber_spacing_mean_mm": int(np.mean(spacings)) if spacings else 0,
            "plywood_thickness_mm": plywood_t,
            "beam_positions_mm":    positions,
            "max_beam_load_n":      round(max_load, 1),
            "cog_offset":           round(cog_offset, 3),
        }

        # Stop when lumber size stops decreasing
        if best_result is None:
            best_result = result
        elif lumber_t < best_result["lumber_thickness_mm"]:
            best_result = result
        elif lumber_t == LUMBER_SIZES[0] and n >= 3:
            break

    return best_result


# ═══════════════════════════════════════════════════════
# 3. SYNTHETIC DATASET GENERATION
# ═══════════════════════════════════════════════════════

def generate_dataset(n_samples: int = 6000) -> pd.DataFrame:
    """
    Generate physics-labeled training data with CoG variation.

    CoG distribution:
      - 60% near center (±15%)    : well-balanced equipment
      - 25% moderately off (±35%) : motors with offset mounting
      - 15% severely off (±45%)   : helicopters, asymmetric parts
    """
    np.random.seed(42)
    records = []

    for _ in range(n_samples):
        # Weight: log-uniform 50 ~ 80,000 kg
        weight = np.exp(np.random.uniform(np.log(50), np.log(80_000)))

        # Box dimensions
        volume_m3 = weight / np.random.uniform(200, 600)
        aspect_wl = np.random.uniform(0.4, 2.5)
        aspect_hw = np.random.uniform(0.3, 2.0)
        length = np.clip((volume_m3 / aspect_wl / aspect_hw) ** (1/3) * 1000, 300, 8000)
        width  = np.clip(length * aspect_wl, 300, 5000)
        height = np.clip(width  * aspect_hw, 200, 4000)

        # CoG position — biased toward center but with realistic spread
        r = np.random.random()
        if r < 0.60:
            cog_x = np.random.uniform(0.35, 0.65)
            cog_y = np.random.uniform(0.35, 0.65)
        elif r < 0.85:
            cog_x = np.random.uniform(0.15, 0.85)
            cog_y = np.random.uniform(0.15, 0.85)
        else:
            cog_x = np.random.uniform(0.05, 0.95)
            cog_y = np.random.uniform(0.05, 0.95)

        d = design_floor_physics(weight, width, length, cog_x, cog_y)

        records.append({
            # Raw inputs
            "weight_kg":             round(weight, 1),
            "width_mm":              round(width, 0),
            "length_mm":             round(length, 0),
            "height_mm":             round(height, 0),
            "cog_x_ratio":           round(cog_x, 3),
            "cog_y_ratio":           round(cog_y, 3),
            # Derived features
            "floor_area_m2":         round((width * length) / 1e6, 4),
            "weight_per_area":       round(weight / ((width * length) / 1e6), 2),
            "log_weight":            round(np.log(weight), 4),
            "span_ratio":            round(width / length, 4),
            "cog_x_offset":          round(abs(cog_x - 0.5), 3),   # 0=center, 0.5=extreme
            "cog_y_offset":          round(abs(cog_y - 0.5), 3),
            "cog_combined_offset":   round(np.sqrt((cog_x-0.5)**2 + (cog_y-0.5)**2), 3),
            # Targets
            "lumber_thickness_mm":   d["lumber_thickness_mm"],
            "lumber_count":          d["lumber_count"],
            "lumber_spacing_max_mm": d["lumber_spacing_max_mm"],
            "lumber_spacing_min_mm": d["lumber_spacing_min_mm"],
            "lumber_spacing_mean_mm":d["lumber_spacing_mean_mm"],
            "plywood_thickness_mm":  d["plywood_thickness_mm"],
        })

    return pd.DataFrame(records)


# ═══════════════════════════════════════════════════════
# 4. MODEL TRAINING
# ═══════════════════════════════════════════════════════

FEATURE_COLS = [
    "weight_kg", "width_mm", "length_mm", "height_mm",
    "cog_x_ratio", "cog_y_ratio",
    "floor_area_m2", "weight_per_area", "log_weight", "span_ratio",
    "cog_x_offset", "cog_y_offset", "cog_combined_offset",
]

TARGET_COLS = [
    "lumber_thickness_mm",
    "lumber_count",
    "lumber_spacing_max_mm",
    "lumber_spacing_min_mm",
    "lumber_spacing_mean_mm",
    "plywood_thickness_mm",
]


def train_model(df: pd.DataFrame):
    X = df[FEATURE_COLS].values
    y = df[TARGET_COLS].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    base = GradientBoostingRegressor(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        random_state=42,
    )
    model = MultiOutputRegressor(base, n_jobs=-1)
    model.fit(X_train_s, y_train)

    y_pred = model.predict(X_test_s)
    metrics = {}
    for i, col in enumerate(TARGET_COLS):
        metrics[col] = {
            "MAE": round(mean_absolute_error(y_test[:, i], y_pred[:, i]), 2),
            "R2":  round(r2_score(y_test[:, i], y_pred[:, i]), 4),
        }

    return model, scaler, metrics


# ═══════════════════════════════════════════════════════
# 5. PREDICTION
# ═══════════════════════════════════════════════════════

def snap_to_stock(value: float, stock: list) -> int:
    for s in stock:
        if s >= value:
            return s
    return stock[-1]


def predict(
    model,
    scaler,
    weight_kg: float,
    width_mm: float,
    length_mm: float,
    height_mm: float,
    cog_x_ratio: float = 0.5,
    cog_y_ratio: float = 0.5,
) -> dict:
    """
    Predict floor design. Returns specs + beam position layout.

    cog_x_ratio: 0.0 = left edge, 0.5 = center, 1.0 = right edge
    cog_y_ratio: 0.0 = front,     0.5 = center, 1.0 = back
    """
    floor_area = (width_mm * length_mm) / 1e6
    cog_x_off  = abs(cog_x_ratio - 0.5)
    cog_y_off  = abs(cog_y_ratio - 0.5)

    features = np.array([[
        weight_kg, width_mm, length_mm, height_mm,
        cog_x_ratio, cog_y_ratio,
        floor_area,
        weight_kg / floor_area,
        np.log(weight_kg),
        width_mm / length_mm,
        cog_x_off, cog_y_off,
        np.sqrt(cog_x_off**2 + cog_y_off**2),
    ]])

    raw = model.predict(scaler.transform(features))[0]

    lumber_t    = snap_to_stock(raw[0], LUMBER_SIZES)
    lumber_n    = max(2, int(round(raw[1])))
    spacing_max = int(np.clip(round(raw[2] / 50) * 50, 150, 700))
    spacing_min = int(np.clip(round(raw[3] / 50) * 50, 100, spacing_max))
    spacing_avg = int(np.clip(round(raw[4] / 50) * 50, spacing_min, spacing_max))
    plywood_t   = snap_to_stock(raw[5], PLYWOOD_SIZES)

    # Physics safety check
    ref = design_floor_physics(weight_kg, width_mm, length_mm, cog_x_ratio, cog_y_ratio)
    safety_ok = (
        lumber_t  >= ref["lumber_thickness_mm"] and
        lumber_n  >= ref["lumber_count"] and
        plywood_t >= ref["plywood_thickness_mm"]
    )
    if not safety_ok:
        lumber_t  = max(lumber_t,  ref["lumber_thickness_mm"])
        lumber_n  = max(lumber_n,  ref["lumber_count"])
        plywood_t = max(plywood_t, ref["plywood_thickness_mm"])

    # Reconstruct actual beam positions using physics engine
    positions, loads = distribute_load_to_beams(
        weight_kg, width_mm, lumber_n, cog_x_ratio
    )
    spacings = [
        round(positions[i+1] - positions[i], 1)
        for i in range(len(positions) - 1)
    ]

    cog_offset_pct = round(abs(cog_x_ratio - 0.5) * 200, 1)  # % from center

    return {
        # Main specs
        "lumber_thickness_mm":   lumber_t,
        "lumber_count":          lumber_n,
        "lumber_spacings_mm":    spacings,            # non-uniform list
        "plywood_thickness_mm":  plywood_t,
        # Layout
        "beam_positions_mm":     positions,
        "cog_x_mm":              round(cog_x_ratio * width_mm, 1),
        "cog_offset_from_center_pct": cog_offset_pct,
        # Safety
        "safety_verified":       safety_ok,
        "uniform_spacing":       cog_offset_pct < 10,
        # Max load info
        "max_beam_load_n":       round(max(loads), 0),
        "max_beam_load_kg":      round(max(loads) / G, 1),
    }


def visualize_floor(result: dict, width_mm: float, label: str = ""):
    """
    ASCII cross-section view of beam layout.
    Shows beam positions + CoG location.
    """
    W = int(width_mm)
    scale = 60 / W    # chars per mm
    bar = ["-"] * 62

    # Place beams
    for pos in result["beam_positions_mm"]:
        idx = int(pos * scale) + 1
        if 0 <= idx < len(bar):
            bar[idx] = "█"

    # Place CoG
    cog_idx = int(result["cog_x_mm"] * scale) + 1
    if 0 <= cog_idx < len(bar):
        bar[cog_idx] = "▼"

    print(f"\n  {label}")
    print(f"  |{''.join(bar)}|")
    print(f"  L{'─'*62}R")
    print(f"  (█=각목  ▼=무게중심  width={W}mm)")

    print(f"\n  각목 간격 상세 (mm):")
    for i, sp in enumerate(result["lumber_spacings_mm"]):
        bar_len = int(sp / 20)
        print(f"    간격{i+1}: {sp:>5.0f}mm  {'▬'*min(bar_len,30)}")


# ═══════════════════════════════════════════════════════
# 6. COST ESTIMATE
# ═══════════════════════════════════════════════════════

LUMBER_PRICE_KRW_PER_M3 = 800_000
PLYWOOD_PRICE_KRW = {9:18000, 12:22000, 15:28000, 18:34000, 21:40000, 24:48000}

def estimate_cost(result: dict, width_mm: float, length_mm: float) -> dict:
    lt = result["lumber_thickness_mm"] / 1000
    lw = LUMBER_WIDTH / 1000
    ll = length_mm / 1000
    n  = result["lumber_count"]
    lumber_cost  = lt * lw * ll * n * LUMBER_PRICE_KRW_PER_M3
    sheets       = np.ceil((width_mm / 1000) / 2.44)
    plywood_cost = sheets * PLYWOOD_PRICE_KRW.get(result["plywood_thickness_mm"], 40000)
    total        = lumber_cost + plywood_cost
    return {
        "lumber_cost_krw":  round(lumber_cost),
        "plywood_cost_krw": round(plywood_cost),
        "total_cost_krw":   round(total),
        "total_cost_usd":   round(total / 1350, 1),
    }


# ═══════════════════════════════════════════════════════
# 7. MAIN
# ═══════════════════════════════════════════════════════

def main():
    print("=" * 65)
    print("  Wooden Box Floor Designer v2 — with Center of Gravity")
    print("=" * 65)

    print("\n[1/4] Generating dataset (n=6000, CoG variation included)...")
    df = generate_dataset(6000)
    df.to_csv("floor_training_data_v2.csv", index=False)
    print(f"      Shape: {df.shape}")
    print(f"      CoG x range: {df['cog_x_ratio'].min():.2f} ~ {df['cog_x_ratio'].max():.2f}")

    print("\n[2/4] Training model...")
    model, scaler, metrics = train_model(df)
    print("\n      Metrics (Test Set):")
    for col, m in metrics.items():
        print(f"        {col:<28} MAE={m['MAE']:>6.2f}  R²={m['R2']:.4f}")

    print("\n[3/4] Saving artifacts...")
    joblib.dump(model,  "floor_model_v2.pkl")
    joblib.dump(scaler, "floor_scaler_v2.pkl")

    print("\n[4/4] Demo Predictions:")
    print("=" * 65)

    cases = [
        {
            "name":    "반도체 장비 (무게중심 중앙)",
            "weight":  3500,
            "W": 1800, "L": 2800, "H": 1600,
            "cog_x":   0.50, "cog_y": 0.50,
        },
        {
            "name":    "반도체 장비 (무게중심 좌측 편중 30%)",
            "weight":  3500,
            "W": 1800, "L": 2800, "H": 1600,
            "cog_x":   0.20, "cog_y": 0.50,
        },
        {
            "name":    "헬리콥터 부품 (무게중심 극단 편중)",
            "weight":  12000,
            "W": 3200, "L": 5000, "H": 2500,
            "cog_x":   0.15, "cog_y": 0.40,
        },
        {
            "name":    "선박 모터 (무게중심 거의 중앙)",
            "weight":  42000,
            "W": 3500, "L": 6000, "H": 3000,
            "cog_x":   0.48, "cog_y": 0.52,
        },
        {
            "name":    "자동차 엔진 블록 (편중 우측 40%)",
            "weight":  1800,
            "W": 1200, "L": 2000, "H": 1000,
            "cog_x":   0.65, "cog_y": 0.55,
        },
    ]

    for tc in cases:
        r    = predict(model, scaler, tc["weight"], tc["W"], tc["L"], tc["H"], tc["cog_x"], tc["cog_y"])
        cost = estimate_cost(r, tc["W"], tc["L"])
        icon = "✅" if r["safety_verified"] else "⚠️ (corrected)"
        layout = "균등 배치" if r["uniform_spacing"] else "비균등 배치 (CoG 보정)"

        print(f"\n  ┌─ {tc['name']}")
        print(f"  │  무게: {tc['weight']:,}kg  |  {tc['W']}×{tc['L']}×{tc['H']}mm")
        print(f"  │  무게중심: X={tc['cog_x']:.0%} Y={tc['cog_y']:.0%}  (중앙기준 {r['cog_offset_from_center_pct']}% 편중)")
        print(f"  ├─ 각목: {r['lumber_thickness_mm']}mm × {r['lumber_count']}개  [{layout}]")
        print(f"  │  간격: {r['lumber_spacings_mm']} mm")
        print(f"  ├─ 합판: {r['plywood_thickness_mm']}mm")
        print(f"  ├─ 최대 단일 각목 하중: {r['max_beam_load_kg']:,}kg")
        print(f"  ├─ 안전 검증: {icon}")
        print(f"  └─ 재료비: ₩{cost['total_cost_krw']:,}  (≈ ${cost['total_cost_usd']})")

        visualize_floor(r, tc["W"], tc["name"])

    print("\n" + "=" * 65)
    print("  Done.")


if __name__ == "__main__":
    main()
