"""
VoltGuard BMS - Model Training Pipeline
Trains XGBoost models on NASA Battery Dataset (real data).
"""

import os
import argparse
import pickle
import numpy as np
import pandas as pd
from typing import Optional

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

from config import (
    CELL_NOMINAL_CAPACITY, CELL_MAX_VOLTAGE, CELL_MIN_VOLTAGE,
    R0, R1, OCV_SOC_TABLE, ML_FEATURE_NAMES, ML_TARGET_NAMES,
    AGING_ACTIVATION_ENERGY, AGING_PRE_EXPONENTIAL, GAS_CONSTANT
)


def load_nasa_data(data_dir: str) -> Optional[pd.DataFrame]:
    """
    Load NASA Battery Dataset .mat files.
    Handles the nested MATLAB struct format properly.
    """
    try:
        from scipy.io import loadmat
    except ImportError:
        print("ERROR: scipy required. Run: pip install scipy")
        return None

    mat_files = [f for f in os.listdir(data_dir) if f.endswith('.mat')]
    if not mat_files:
        print(f"No .mat files found in {data_dir}")
        return None

    all_data = []
    
    for mat_file in sorted(mat_files):
        path = os.path.join(data_dir, mat_file)
        battery_id = mat_file.replace('.mat', '')
        print(f"Loading {mat_file}...")

        try:
            mat = loadmat(path, simplify_cells=True)
            
            # Find the battery variable (skip metadata keys)
            battery_var = None
            for key in mat:
                if not key.startswith('__'):
                    battery_var = key
                    break
            
            if battery_var is None:
                print(f"  Skipping {mat_file}: no battery data found")
                continue

            battery = mat[battery_var]
            
            # Navigate nested structure - handle different formats
            cycles = None
            if isinstance(battery, dict):
                cycles = battery.get('cycle', None)
            elif hasattr(battery, 'dtype') and battery.dtype.names:
                # Structured numpy array
                try:
                    battery = battery.flat[0] if battery.ndim > 0 else battery
                    if hasattr(battery, 'dtype') and 'cycle' in battery.dtype.names:
                        cycles = battery['cycle']
                    else:
                        cycles = battery
                except:
                    cycles = battery
            
            if cycles is None:
                # Try direct access
                try:
                    cycles = mat[battery_var]['cycle'][0, 0][0]
                except:
                    try:
                        cycles = mat[battery_var][0, 0]['cycle'][0]
                    except:
                        print(f"  Skipping {mat_file}: cannot parse cycle data")
                        continue

            # Ensure cycles is iterable
            if not hasattr(cycles, '__len__'):
                cycles = [cycles]
            
            # If cycles is a numpy array, flatten it
            if isinstance(cycles, np.ndarray):
                cycles = cycles.flatten()

            discharge_count = 0
            for i, cycle in enumerate(cycles):
                try:
                    # Get cycle type
                    cycle_type = None
                    if isinstance(cycle, dict):
                        cycle_type = str(cycle.get('type', ''))
                        data = cycle.get('data', {})
                    elif hasattr(cycle, 'dtype') and cycle.dtype.names:
                        if 'type' in cycle.dtype.names:
                            t = cycle['type']
                            cycle_type = str(t.flat[0]) if hasattr(t, 'flat') else str(t)
                        if 'data' in cycle.dtype.names:
                            data = cycle['data']
                            if hasattr(data, 'flat'):
                                data = data.flat[0]
                    else:
                        continue

                    if cycle_type is None or 'discharge' not in cycle_type.lower():
                        continue

                    # Extract measurements
                    def get_field(d, name):
                        if isinstance(d, dict):
                            return np.array(d.get(name, [])).flatten()
                        elif hasattr(d, 'dtype') and d.dtype.names and name in d.dtype.names:
                            val = d[name]
                            if hasattr(val, 'flat'):
                                val = val.flat[0] if val.size == 1 and hasattr(val.flat[0], '__len__') else val
                            return np.array(val).flatten()
                        return np.array([])

                    voltage = get_field(data, 'Voltage_measured')
                    current = get_field(data, 'Current_measured')
                    temp = get_field(data, 'Temperature_measured')
                    time_arr = get_field(data, 'Time')
                    
                    # Also try alternate field names
                    if len(voltage) == 0:
                        voltage = get_field(data, 'Voltage_load')
                    if len(current) == 0:
                        current = get_field(data, 'Current_load')

                    if len(voltage) < 10 or len(current) < 10:
                        continue
                    
                    # Ensure same length
                    min_len = min(len(voltage), len(current), len(temp) if len(temp) > 0 else len(voltage))
                    if len(temp) == 0:
                        temp = np.full(min_len, 25.0)
                    
                    voltage = voltage[:min_len]
                    current = current[:min_len]
                    temp = temp[:min_len]

                    # Try to get capacity
                    cap = CELL_NOMINAL_CAPACITY
                    try:
                        cap_arr = get_field(data, 'Capacity')
                        if len(cap_arr) > 0:
                            cap = float(cap_arr[-1]) if cap_arr[-1] > 0 else CELL_NOMINAL_CAPACITY
                    except:
                        pass

                    df_cycle = pd.DataFrame({
                        'voltage': voltage.astype(float),
                        'current': np.abs(current.astype(float)),  # NASA uses negative for discharge
                        'temperature': temp.astype(float),
                        'capacity': cap,
                        'cycle_num': i,
                        'battery': battery_id,
                    })
                    
                    # Remove invalid rows
                    df_cycle = df_cycle.replace([np.inf, -np.inf], np.nan).dropna()
                    df_cycle = df_cycle[(df_cycle['voltage'] > 1.0) & (df_cycle['voltage'] < 5.0)]
                    
                    if len(df_cycle) > 10:
                        all_data.append(df_cycle)
                        discharge_count += 1

                except Exception as e:
                    continue

            print(f"  Extracted {discharge_count} discharge cycles from {battery_id}")

        except Exception as e:
            print(f"  Error loading {mat_file}: {e}")
            import traceback
            traceback.print_exc()

    if not all_data:
        print("No discharge data extracted. Check .mat file format.")
        return None

    combined = pd.concat(all_data, ignore_index=True)
    print(f"\nTotal samples: {len(combined)} from {len(all_data)} discharge cycles")
    return combined


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute all 17 ML features from raw NASA data.
    """
    voltage = df['voltage'].values
    current = df['current'].values
    temp = df['temperature'].values
    capacity = df['capacity'].values if 'capacity' in df else np.full(len(df), CELL_NOMINAL_CAPACITY)
    cycle_num = df['cycle_num'].values if 'cycle_num' in df else np.zeros(len(df))

    n = len(df)
    dt = 1.0  # Assume 1s sampling

    # SoC estimation (coulomb counting from voltage)
    soc_table = np.array(OCV_SOC_TABLE['soc'])
    ocv_table = np.array(OCV_SOC_TABLE['ocv'])
    soc = np.interp(voltage, ocv_table, soc_table)
    soc = np.clip(soc, 0.01, 0.99)

    # Delta features
    delta_v = np.diff(voltage, prepend=voltage[0])
    delta_t = np.diff(temp, prepend=temp[0])
    delta_i = np.diff(current, prepend=current[0])

    # Rolling statistics (30-sample window)
    window = min(30, max(3, n // 10))
    s_curr = pd.Series(current)
    s_temp = pd.Series(temp)
    s_volt = pd.Series(voltage)

    avg_curr_30 = s_curr.rolling(window, min_periods=1).mean().values
    avg_temp_30 = s_temp.rolling(window, min_periods=1).mean().values
    max_temp_30 = s_temp.rolling(window, min_periods=1).max().values
    var_volt_30 = s_volt.rolling(window, min_periods=1).var().fillna(0).values

    # C-rate
    cap_vals = np.where(capacity > 0, capacity, CELL_NOMINAL_CAPACITY)
    c_rate = np.abs(current) / cap_vals

    # Power
    power = voltage * current

    # Internal resistance estimate (simplified)
    r_internal = np.full(n, R0)
    temp_factor = 1.0 + 0.015 * (25.0 - temp)
    r_internal = R0 * np.clip(temp_factor, 0.7, 2.5)

    # Ah throughput (cumulative)
    ah_throughput = np.cumsum(np.abs(current) * dt / 3600.0)

    # Temperature gradient
    temp_gradient = np.gradient(temp)

    # Build feature DataFrame
    features = pd.DataFrame({
        'voltage': voltage,
        'current': current,
        'temperature': temp,
        'soc': soc,
        'delta_voltage': delta_v,
        'delta_temp': delta_t,
        'delta_current': delta_i,
        'avg_current_30s': avg_curr_30,
        'avg_temp_30s': avg_temp_30,
        'max_temp_30s': max_temp_30,
        'c_rate': c_rate,
        'power': power,
        'internal_resistance_est': r_internal,
        'cycle_count': cycle_num.astype(float),
        'total_ah_throughput': ah_throughput,
        'temp_gradient': temp_gradient,
        'voltage_variance_30s': var_volt_30,
    })

    # Compute targets
    temp_stress = 1.0 / (1.0 + np.exp(-(temp - 40.0) / 5.0))
    crate_stress = np.minimum(1.0, (c_rate / 2.0) ** 1.5)
    soc_stress = 4.0 * (soc - 0.5) ** 2
    grad_stress = np.minimum(1.0, np.abs(temp_gradient) / 2.0)
    var_stress = np.minimum(1.0, var_volt_30 * 1000)

    stress_index = np.clip(
        0.30 * temp_stress + 0.25 * crate_stress + 0.20 * soc_stress +
        0.15 * grad_stress + 0.10 * var_stress, 0, 1
    )

    # Temperature prediction (shifted by 60 samples)
    shift = min(60, n - 1)
    temp_pred_60 = np.roll(temp, -shift)
    temp_pred_60[-shift:] = temp[-shift:]

    # Degradation rate (Arrhenius)
    temp_kelvin = temp + 273.15
    deg_rate = AGING_PRE_EXPONENTIAL * np.exp(
        -AGING_ACTIVATION_ENERGY / (GAS_CONSTANT * temp_kelvin)
    ) * (1 + stress_index)
    deg_rate = np.clip(deg_rate, 0, 0.1)

    # RUL
    max_cycle = float(np.max(cycle_num)) if np.max(cycle_num) > 0 else 500
    rul = np.maximum(100, 2000 - cycle_num * (2000 / max(max_cycle, 1)) * 0.8)

    features['stress_index'] = stress_index
    features['temp_prediction_60s'] = temp_pred_60
    features['degradation_rate'] = deg_rate
    features['remaining_useful_life'] = rul

    # Clean up
    features = features.replace([np.inf, -np.inf], np.nan).dropna()
    
    return features


def train_models(data: pd.DataFrame, output_dir: str = "./models") -> dict:
    """Train XGBoost prediction models."""
    if not HAS_SKLEARN:
        raise ImportError("scikit-learn required: pip install scikit-learn")

    os.makedirs(output_dir, exist_ok=True)

    X = data[ML_FEATURE_NAMES].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    models = {}
    results = {}

    target_key_map = {
        'stress_index': 'stress',
        'temp_prediction_60s': 'temp',
        'degradation_rate': 'degradation',
        'remaining_useful_life': 'rul',
    }

    for target_name in ML_TARGET_NAMES:
        print(f"\nTraining: {target_name}")
        y = data[target_name].values

        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42
        )

        if HAS_XGB:
            model = xgb.XGBRegressor(
                n_estimators=200, max_depth=6, learning_rate=0.1,
                subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1,
            )
        else:
            model = GradientBoostingRegressor(
                n_estimators=200, max_depth=6, learning_rate=0.1,
                subsample=0.8, random_state=42,
            )

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        short_key = target_key_map[target_name]
        models[short_key] = model
        results[target_name] = {'mse': round(mse, 6), 'mae': round(mae, 6), 'r2': round(r2, 4)}

        print(f"  MSE: {mse:.6f} | MAE: {mae:.6f} | R²: {r2:.4f}")

        if hasattr(model, 'feature_importances_'):
            importance = dict(zip(ML_FEATURE_NAMES, model.feature_importances_))
            top = sorted(importance.items(), key=lambda x: -x[1])[:5]
            print(f"  Top features: {', '.join(f'{k}={v:.3f}' for k, v in top)}")

    model_path = os.path.join(output_dir, "bms_models.pkl")
    with open(model_path, 'wb') as f:
        pickle.dump({'models': models, 'scaler': scaler, 'results': results}, f)
    print(f"\nModels saved: {model_path}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="VoltGuard BMS — Model Training Pipeline (real data only)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Data sources (in priority order):
  --nasa       NASA PCoE dataset (.mat files, B0005–B0018)
  --csv        Custom CSV with columns: voltage, current, temperature, capacity

NOTE: Synthetic data generation has been removed. Only real,
      verified battery measurement data is accepted.

Examples:
  python train_model.py --nasa --data_dir ./data
  python train_model.py --data_dir ./data          # auto-detects CSV or .mat
        """,
    )
    parser.add_argument("--data_dir", default="./data",
                        help="Directory containing .mat or .csv data files")
    parser.add_argument("--output_dir", default="./models",
                        help="Directory to save trained models")
    parser.add_argument("--nasa", action="store_true",
                        help="Explicitly parse .mat files as NASA PCoE format")
    args = parser.parse_args()

    print("=" * 60)
    print("  VoltGuard BMS — Training on Real Battery Data")
    print("  Data source: NASA PCoE / custom CSV only")
    print("=" * 60)

    raw_data = None

    # ── Attempt NASA .mat loading ─────────────────────────────────────
    mat_files = [f for f in os.listdir(args.data_dir) if f.endswith(".mat")] \
        if os.path.isdir(args.data_dir) else []

    if args.nasa or mat_files:
        print(f"\nFound {len(mat_files)} .mat file(s) in '{args.data_dir}' — loading NASA PCoE data...")
        raw_data = load_nasa_data(args.data_dir)
        if raw_data is not None:
            print(f"NASA data loaded: {len(raw_data):,} raw samples")

    # ── Attempt CSV loading ───────────────────────────────────────────
    if raw_data is None:
        csv_files = [f for f in os.listdir(args.data_dir) if f.endswith(".csv")] \
            if os.path.isdir(args.data_dir) else []
        if csv_files:
            print(f"\nFound CSV file(s): {csv_files}. Loading...")
            frames = []
            for csv_file in csv_files:
                try:
                    df = pd.read_csv(os.path.join(args.data_dir, csv_file))
                    required = {"voltage", "current", "temperature"}
                    if not required.issubset(df.columns):
                        print(f"  Skipping {csv_file}: missing columns {required - set(df.columns)}")
                        continue
                    if "cycle_num" not in df.columns:
                        df["cycle_num"] = 0
                    if "battery" not in df.columns:
                        df["battery"] = csv_file
                    frames.append(df)
                    print(f"  {csv_file}: {len(df):,} rows loaded")
                except Exception as exc:
                    print(f"  {csv_file}: error — {exc}")
            if frames:
                raw_data = pd.concat(frames, ignore_index=True)

    # ── No real data found — abort with clear message ─────────────────
    if raw_data is None or len(raw_data) == 0:
        print("\n" + "=" * 60)
        print("  ERROR: No real battery data found.")
        print("=" * 60)
        print("""
To train the models, provide one of the following:

  Option A — NASA PCoE Battery Dataset (recommended):
    1. Download from: https://ti.arc.nasa.gov/tech/dash/groups/pcoe/
                      prognostic-data-repository/
    2. Place B0005.mat, B0006.mat, B0007.mat, B0018.mat in ./data/
    3. Run: python train_model.py --nasa --data_dir ./data

  Option B — Custom CSV:
    1. Prepare a CSV with columns: voltage, current, temperature, capacity
    2. Place in ./data/
    3. Run: python train_model.py --data_dir ./data

Synthetic data generation is not supported in VoltGuard BMS 2.0.
All models must be trained on verified, real-world battery measurements.
        """)
        raise SystemExit(1)

    print(f"\nEngineering features from {len(raw_data):,} raw samples...")
    feature_data = engineer_features(raw_data)
    print(f"Feature matrix: {feature_data.shape[0]:,} samples × {feature_data.shape[1]} columns")
    print(f"Targets: {ML_TARGET_NAMES}")

    os.makedirs(args.data_dir, exist_ok=True)
    processed_path = os.path.join(args.data_dir, "processed_features.csv")
    feature_data.to_csv(processed_path, index=False)
    print(f"Processed features saved to {processed_path}")

    results = train_models(feature_data, args.output_dir)

    print("\n" + "=" * 60)
    print("  TRAINING COMPLETE")
    print("=" * 60)
    for target, m in results.items():
        status = "GOOD" if m['r2'] > 0.7 else "OK" if m['r2'] > 0.4 else "NEEDS MORE DATA"
        print(f"  {target:30s}  R²={m['r2']:.4f}  MAE={m['mae']:.6f}  [{status}]")
    print(f"\nModels saved to {args.output_dir}/bms_models.pkl")