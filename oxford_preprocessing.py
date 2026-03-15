"""
Oxford Battery Degradation Dataset 1 — Preprocessing
=====================================================
Loads the Oxford .mat file, extracts physics-based features from
characterisation checkpoints, interpolates to per-cycle resolution,
and computes RUL targets. Outputs battery_data_processed.pkl.

Reference: Birkl, C.R., "Diagnosis and Prognosis of Degradation in
Lithium-Ion Batteries", PhD thesis, University of Oxford, 2017.
"""

import os
import numpy as np
import pandas as pd
import scipy.io
from scipy.interpolate import PchipInterpolator
from scipy.stats import linregress

# ──────────────────────────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────────────────────────
MAT_FILE = "Oxford_Battery_Degradation_Dataset_1.mat"
OUTPUT_FILE = "battery_data_processed.pkl"
EOL_THRESHOLD = 0.80          # End-of-life at 80 % of initial capacity
NOMINAL_CURRENT_A = 0.740     # 1 C = 740 mA for 740 mAh cells
SOC_WINDOW = (0.20, 0.80)     # SOC window for internal resistance calc
INTERPOLATION_NOISE_FRAC = 0.005  # σ = 0.5 % of feature range
RANDOM_SEED = 42

print("=" * 80)
print("OXFORD BATTERY DEGRADATION DATASET - PREPROCESSING")
print("=" * 80)


# ──────────────────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────────────────
def _safe_field(struct, field):
    """Get field from mat_struct, return None if missing."""
    if field in struct._fieldnames:
        return getattr(struct, field)
    return None


def _voltage_in_soc_window(v, q, soc_lo, soc_hi):
    """Return voltage values in the given SOC window (fraction of max |q|)."""
    q_abs = np.abs(q)
    q_max = np.max(q_abs)
    if q_max == 0:
        return v
    soc = q_abs / q_max
    mask = (soc >= soc_lo) & (soc <= soc_hi)
    if np.sum(mask) < 2:
        return v  # fallback to full range
    return v[mask]


def extract_checkpoint_features(cell_struct, cell_name):
    """Extract features at each characterisation checkpoint for one cell.

    Returns a list of dicts, one per checkpoint.
    """
    cycles = cell_struct._fieldnames
    cycle_nums = sorted([int(c.replace("cyc", "")) for c in cycles])

    # Get initial capacity for normalisation
    cyc0 = getattr(cell_struct, f"cyc{cycle_nums[0]:04d}")
    initial_cap = np.max(cyc0.C1dc.q) - np.min(cyc0.C1dc.q)
    if initial_cap <= 0:
        # Try charge side
        initial_cap = np.max(cyc0.C1ch.q) - np.min(cyc0.C1ch.q)

    rows = []
    cumulative_time = 0.0

    for cyc_num in cycle_nums:
        cyc = getattr(cell_struct, f"cyc{cyc_num:04d}")
        c1dc = cyc.C1dc       # 1 C discharge
        c1ch = cyc.C1ch       # 1 C charge
        ocv_dc = _safe_field(cyc, "OCVdc")  # pseudo-OCV discharge

        v_dc = c1dc.v
        q_dc = c1dc.q
        t_dc = c1dc.t
        T_dc = c1dc.T

        v_ch = c1ch.v
        q_ch = c1ch.q
        t_ch = c1ch.t

        # 1. Capacity
        capacity = np.max(q_dc) - np.min(q_dc)
        if capacity <= 0:
            capacity = np.abs(np.max(q_dc) - np.min(q_dc))

        # 2-3. Normalised capacity and loss
        cap_norm = capacity / initial_cap if initial_cap > 0 else 1.0
        cap_loss = 1.0 - cap_norm

        # 4. Cycle index
        cycle_index = cyc_num

        # 5. Voltage features
        mean_voltage = np.mean(v_dc)
        voltage_range = np.max(v_dc) - np.min(v_dc)

        # Voltage slope (linear regression of v vs q during discharge)
        q_dc_shifted = q_dc - np.min(q_dc)
        if len(q_dc_shifted) > 2 and np.std(q_dc_shifted) > 0:
            slope, _, _, _, _ = linregress(q_dc_shifted, v_dc)
            voltage_slope = slope
        else:
            voltage_slope = 0.0

        # 6. Temperature features
        mean_temp = np.mean(T_dc)
        temp_rise = np.max(T_dc) - np.min(T_dc)

        # ΔT rate: temperature rise in first 10 minutes of discharge
        t_dc_s = t_dc - t_dc[0]  # time from start of discharge
        mask_10min = t_dc_s <= 600  # first 600 seconds
        if np.sum(mask_10min) > 2:
            T_early = T_dc[mask_10min]
            t_early = t_dc_s[mask_10min]
            dt = t_early[-1] - t_early[0]
            delta_temp_rate = (T_early[-1] - T_early[0]) / dt if dt > 0 else 0.0
        else:
            delta_temp_rate = 0.0

        # 7. Internal resistance proxy (SOC-aligned)
        v_1c_soc = _voltage_in_soc_window(v_dc, q_dc, *SOC_WINDOW)
        if ocv_dc is not None:
            v_ocv_soc = _voltage_in_soc_window(ocv_dc.v, ocv_dc.q, *SOC_WINDOW)
            internal_resistance = (np.mean(v_ocv_soc) - np.mean(v_1c_soc)) / NOMINAL_CURRENT_A
        else:
            internal_resistance = 0.0

        # 8. Charge time
        charge_time = np.max(t_ch) - np.min(t_ch)

        # 9. Energy (trapezoidal integral of V·dq during discharge)
        q_sorted_idx = np.argsort(q_dc)
        energy = np.abs(np.trapezoid(v_dc[q_sorted_idx], q_dc[q_sorted_idx]))

        # 10. Voltage plateau length
        # Time spent within ±20 mV of median discharge voltage
        median_v = np.median(v_dc)
        plateau_mask = np.abs(v_dc - median_v) <= 0.020
        if np.sum(plateau_mask) > 1:
            t_plateau = t_dc_s[plateau_mask]
            voltage_plateau_length = np.max(t_plateau) - np.min(t_plateau)
        else:
            voltage_plateau_length = 0.0

        # 11. Cumulative time elapsed
        discharge_duration = np.max(t_dc) - np.min(t_dc)
        cumulative_time += discharge_duration
        time_elapsed = cumulative_time

        rows.append({
            "battery_id": cell_name,
            "cycle_index": cycle_index,
            "capacity": capacity,
            "cap_norm": cap_norm,
            "cap_loss": cap_loss,
            "mean_voltage": mean_voltage,
            "voltage_range": voltage_range,
            "voltage_slope": voltage_slope,
            "mean_temp": mean_temp,
            "temp_rise": temp_rise,
            "delta_temp_rate": delta_temp_rate,
            "internal_resistance": internal_resistance,
            "charge_time": charge_time,
            "energy": energy,
            "voltage_plateau_length": voltage_plateau_length,
            "time_elapsed": time_elapsed,
        })

    return rows, initial_cap


def interpolate_to_per_cycle(df_cell, initial_cap, rng):
    """Interpolate checkpoint features to per-cycle resolution using PCHIP.

    Adds small Gaussian noise to interpolated (non-checkpoint) cycles to
    prevent the model from overfitting to perfectly smooth curves.
    """
    checkpoint_cycles = df_cell["cycle_index"].values
    max_cycle = int(checkpoint_cycles[-1])

    # Target: every integer cycle
    all_cycles = np.arange(0, max_cycle + 1)

    # Columns to interpolate
    feature_cols = [
        "capacity", "cap_norm", "cap_loss",
        "mean_voltage", "voltage_range", "voltage_slope",
        "mean_temp", "temp_rise", "delta_temp_rate",
        "internal_resistance", "charge_time", "energy",
        "voltage_plateau_length", "time_elapsed",
    ]

    interpolated = {"battery_id": df_cell["battery_id"].iloc[0], "cycle_index": all_cycles}

    # Track which cycles are actual checkpoints vs interpolated
    is_checkpoint = np.isin(all_cycles, checkpoint_cycles)

    for col in feature_cols:
        values = df_cell[col].values

        # PCHIP preserves monotonicity
        interp_fn = PchipInterpolator(checkpoint_cycles, values, extrapolate=False)
        interp_values = interp_fn(all_cycles)

        # Fill any NaN at edges via forward/backward fill
        interp_series = pd.Series(interp_values)
        interp_values = interp_series.ffill().bfill().values

        # Add small Gaussian noise to interpolated-only cycles
        feat_range = np.max(values) - np.min(values)
        if feat_range > 0:
            noise = rng.normal(0, INTERPOLATION_NOISE_FRAC * feat_range, len(all_cycles))
            noise[is_checkpoint] = 0  # keep checkpoint values exact
            interp_values = interp_values + noise

        interpolated[col] = interp_values

    result = pd.DataFrame(interpolated)

    # Re-clip cap_norm to [0, 1] after noise
    result["cap_norm"] = result["cap_norm"].clip(0, 1)
    result["cap_loss"] = 1.0 - result["cap_norm"]

    return result


def compute_rul(df_cell, initial_cap):
    """Compute RUL for a single cell. EOL = cycle where capacity first drops
    below EOL_THRESHOLD * initial_cap.  If never reached, use last cycle.
    """
    eol_cap = EOL_THRESHOLD * initial_cap
    below_eol = df_cell[df_cell["capacity"] <= eol_cap]

    if len(below_eol) > 0:
        eol_cycle = below_eol["cycle_index"].iloc[0]
    else:
        eol_cycle = df_cell["cycle_index"].iloc[-1]

    df_cell = df_cell.copy()
    df_cell["rul"] = eol_cycle - df_cell["cycle_index"]
    df_cell["rul"] = df_cell["rul"].clip(lower=0)

    return df_cell


# ──────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────
def main():
    mat_path = MAT_FILE
    if not os.path.exists(mat_path):
        raise FileNotFoundError(f"Cannot find {mat_path}")

    print(f"\n[*] Loading {mat_path} ...")
    mat = scipy.io.loadmat(mat_path, squeeze_me=True, struct_as_record=False)

    cell_keys = [k for k in mat.keys() if k.startswith("Cell")]
    print(f"  Found {len(cell_keys)} cells: {cell_keys}")

    rng = np.random.RandomState(RANDOM_SEED)
    all_dfs = []

    for cell_name in sorted(cell_keys):
        print(f"\n[+] Processing {cell_name} ...")
        cell_struct = mat[cell_name]

        # 1. Extract checkpoint features
        rows, initial_cap = extract_checkpoint_features(cell_struct, cell_name)
        df_checkpoints = pd.DataFrame(rows)
        print(f"  Checkpoints: {len(df_checkpoints)}, "
              f"cycle range: {df_checkpoints['cycle_index'].min()}-{df_checkpoints['cycle_index'].max()}, "
              f"initial cap: {initial_cap:.1f} mAh")

        # 2. Interpolate to per-cycle
        df_interp = interpolate_to_per_cycle(df_checkpoints, initial_cap, rng)
        print(f"  Interpolated: {len(df_interp)} per-cycle rows")

        # 3. Compute RUL
        df_interp = compute_rul(df_interp, initial_cap)
        eol = df_interp[df_interp["rul"] == 0]["cycle_index"]
        eol_cycle = eol.iloc[0] if len(eol) > 0 else "N/A"
        print(f"  EOL cycle (80% cap): {eol_cycle}")

        all_dfs.append(df_interp)

    # Combine all cells
    df = pd.concat(all_dfs, ignore_index=True)

    # Final cleanup
    df = df.ffill().bfill().fillna(0)

    print(f"\n{'=' * 80}")
    print(f"[OK] PREPROCESSING COMPLETE")
    print(f"{'=' * 80}")
    print(f"  Total rows:    {len(df):,}")
    print(f"  Batteries:     {df['battery_id'].nunique()}")
    print(f"  Features:      {[c for c in df.columns if c not in ['battery_id', 'rul']]}")
    print(f"  NaN count:     {df.isna().sum().sum()}")
    print(f"  RUL range:     {df['rul'].min():.0f} - {df['rul'].max():.0f} cycles")

    # Save
    df.to_pickle(OUTPUT_FILE)
    print(f"\n[SAVED] {OUTPUT_FILE} ({os.path.getsize(OUTPUT_FILE) / 1e6:.1f} MB)")

    # Per-cell summary
    print(f"\nPer-Cell Summary:")
    summary = df.groupby("battery_id").agg(
        rows=("cycle_index", "count"),
        max_cycle=("cycle_index", "max"),
        cap_start=("capacity", "first"),
        cap_end=("capacity", "last"),
        eol_rul_0=("rul", lambda x: (x == 0).sum()),
    )
    print(summary.to_string())

    return df


if __name__ == "__main__":
    df = main()
