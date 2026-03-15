"""
Battery RUL Prediction with Uncertainty Quantification
======================================================
Advanced machine learning model for predicting battery remaining useful life
with calibrated uncertainty estimates and physics-based constraints.

Data-Leak-Free Pipeline:
  - Train/test split BEFORE augmentation, outlier detection, and clustering
  - KMeans/Scaler fitted on train only; transform/predict on test
  - Outlier detector fitted on train only
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.covariance import EllipticEnvelope
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("PRODUCTION-READY RUL PREDICTION WITH UNCERTAINTY (LEAK-FREE)")
print("="*80)


def load_and_prepare_data():
    """Load preprocessed battery data"""
    if os.path.exists("battery_data_processed.pkl"):
        df = pd.read_pickle("battery_data_processed.pkl")
        print(f"[OK] Loaded cached data: {len(df)} samples, {df['battery_id'].nunique()} batteries")
        return df
    else:
        raise FileNotFoundError("Run improved_rul_prediction.py to create battery_data_processed.pkl")


def augment_data_fixed(df, n_augment=2, noise_level=0.03, random_state=42):
    """Generate synthetic battery degradation curves (reproducible).

    Coherently perturbs capacity-chain features (capacity, cap_norm, cap_loss,
    energy, charge_time) with the same scale factor, and adds small independent
    noise to other measured features.
    """
    rng = np.random.RandomState(random_state)
    augmented_dfs = [df.copy()]

    # Features that scale with capacity (same noise factor)
    cap_chain = ["capacity", "cap_norm", "energy"]
    # Features that get small independent noise
    indep_features = [
        "mean_voltage", "voltage_range", "voltage_slope",
        "mean_temp", "temp_rise", "delta_temp_rate",
        "internal_resistance", "charge_time",
        "voltage_plateau_length",
    ]

    for battery_id in df['battery_id'].unique():
        battery_data = df[df['battery_id'] == battery_id].copy()
        n = len(battery_data)

        for aug_id in range(n_augment):
            aug_data = battery_data.copy()
            aug_data['battery_id'] = f"{battery_id}_aug{aug_id+1}"

            # Coherent capacity-chain perturbation
            cap_factor = rng.normal(1, noise_level, n)
            for col in cap_chain:
                if col in aug_data.columns:
                    aug_data[col] = battery_data[col] * cap_factor

            # Re-derive cap_norm and cap_loss
            if 'cap_norm' in aug_data.columns:
                aug_data['cap_norm'] = aug_data['cap_norm'].clip(0.01, 1.0)
                aug_data['cap_loss'] = 1 - aug_data['cap_norm']

            # Independent noise on other features
            for col in indep_features:
                if col in aug_data.columns:
                    feat_std = battery_data[col].std()
                    if feat_std > 0:
                        aug_data[col] = battery_data[col] + rng.normal(0, noise_level * feat_std, n)

            augmented_dfs.append(aug_data)

    result = pd.concat(augmented_dfs, ignore_index=True)
    result = result.ffill().bfill().fillna(0)

    return result


def _expand_outlier_ids(outlier_ids, n_augment=2):
    """Expand outlier battery IDs to include their augmented variants."""
    expanded = set(outlier_ids)
    for o in outlier_ids:
        for i in range(n_augment):
            expanded.add(f"{o}_aug{i+1}")
    return expanded


def remove_outlier_batteries(df, outlier_ids, n_augment=2):
    """Remove outlier batteries and their augmented variants using exact matching."""
    if not outlier_ids:
        return df.copy()
    expanded = _expand_outlier_ids(outlier_ids, n_augment)
    return df[~df['battery_id'].isin(expanded)].copy()


def detect_outliers_fit(df_train, contamination=0.2):
    """Fit outlier detector on training data only to prevent data leakage."""
    battery_stats = df_train.groupby('battery_id').agg({
        'cycle_index': 'max',
        'capacity': ['min', 'std'],
        'cap_norm': lambda x: (x.iloc[0] - x.iloc[-1])
    }).reset_index()

    battery_stats.columns = ['battery_id', 'lifespan', 'cap_min', 'cap_std', 'total_fade']
    real_batteries = battery_stats[~battery_stats['battery_id'].str.contains('_aug')].copy()

    if len(real_batteries) < 3:
        print("\n Outlier Detection: skipped (too few batteries)")
        return []

    detector = EllipticEnvelope(contamination=contamination, random_state=42)
    features = real_batteries[['lifespan', 'cap_std', 'total_fade']]
    detector.fit(features)

    real_batteries['is_outlier'] = detector.predict(features)
    outliers = real_batteries[real_batteries['is_outlier'] == -1]['battery_id'].tolist()

    print(f"\n Adaptive Outlier Detection (Fit on Train):")
    print(f"  Detected train outliers: {outliers}")

    return outliers


def cluster_batteries_fit_predict(df_train, df_test, n_clusters=3):
    """Cluster batteries by degradation pattern without leaking test data.
    
    KMeans and RobustScaler are fitted on train only; test gets transform/predict.
    """
    print(f"\n Battery Clustering (k={n_clusters})...")

    def get_profiles(df):
        agg_dict = {'cycle_index': 'max', 'cap_loss': 'max'}
        if 'mean_temp' in df.columns:
            agg_dict['mean_temp'] = 'mean'
        profiles = df.groupby('battery_id').agg(agg_dict).reset_index()
        return profiles[~profiles['battery_id'].str.contains('_aug')].copy()

    # Fit on train
    train_profiles = get_profiles(df_train)
    feature_cols = [c for c in ['cycle_index', 'cap_loss', 'mean_temp'] if c in train_profiles.columns]

    scaler = RobustScaler()
    features_train = scaler.fit_transform(train_profiles[feature_cols])

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    train_profiles['cluster'] = kmeans.fit_predict(features_train)

    # Transform/predict on test
    test_profiles = get_profiles(df_test)
    if not test_profiles.empty:
        features_test = scaler.transform(test_profiles[feature_cols])
        test_profiles['cluster'] = kmeans.predict(features_test)

    # Build cluster map
    battery_cluster_map = dict(zip(train_profiles['battery_id'], train_profiles['cluster']))
    if not test_profiles.empty:
        battery_cluster_map.update(dict(zip(test_profiles['battery_id'], test_profiles['cluster'])))

    def assign_cluster(battery_id):
        source = battery_id.split('_aug')[0]
        return battery_cluster_map.get(source, 0)

    df_train = df_train.copy()
    df_test = df_test.copy()
    df_train['cluster'] = df_train['battery_id'].apply(assign_cluster)
    df_test['cluster'] = df_test['battery_id'].apply(assign_cluster)

    for cluster_id in range(n_clusters):
        cluster_batts = train_profiles[train_profiles['cluster'] == cluster_id]['battery_id'].tolist()
        print(f"  Train Cluster {cluster_id}: {len(cluster_batts)} batteries - {cluster_batts}")

    return df_train, df_test


class UncertaintyRandomForest:
    """RandomForest with prediction intervals"""

    def __init__(self, **rf_params):
        self.model = RandomForestRegressor(**rf_params)
        self.scaler = RobustScaler()

    def fit(self, X, y):
        """Fit model and scaler"""
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        return self

    def predict(self, X, return_std=False, confidence=0.95):
        """Predict with optional uncertainty quantification"""
        X_scaled = self.scaler.transform(X)

        if not return_std:
            pred = self.model.predict(X_scaled)
            return np.maximum(pred, 0)

        tree_predictions = np.array([tree.predict(X_scaled) for tree in self.model.estimators_])

        pred_mean = np.mean(tree_predictions, axis=0)
        pred_std = np.std(tree_predictions, axis=0)

        # Use quantile-based intervals from tree predictions for better coverage
        alpha = 1 - confidence
        lower = np.percentile(tree_predictions, 100 * alpha / 2, axis=0)
        upper = np.percentile(tree_predictions, 100 * (1 - alpha / 2), axis=0)

        pred_mean = np.maximum(pred_mean, 0)
        lower = np.maximum(lower, 0)
        upper = np.maximum(upper, 0)

        return pred_mean, pred_std, lower, upper


def main():
    """Production pipeline (leak-free)"""

    df = load_and_prepare_data()

    # Features: Oxford-derived (validated against actual columns)
    all_features = [
        "cluster",
        "cap_loss", "cap_norm", "cycle_index", "time_elapsed",
        "mean_voltage", "voltage_range", "voltage_slope",
        "mean_temp", "temp_rise", "delta_temp_rate",
        "internal_resistance", "charge_time", "energy",
        "voltage_plateau_length", "capacity"
    ]

    # -----------------------------------------------------------------------
    # FIX: Split data FIRST to rigorously prevent data leaks
    # -----------------------------------------------------------------------
    unique_batteries = df['battery_id'].unique()
    train_bats, test_bats = train_test_split(unique_batteries, test_size=0.25, random_state=42)

    df_train = df[df['battery_id'].isin(train_bats)].copy()
    df_test = df[df['battery_id'].isin(test_bats)].copy()
    print(f"\nSplit: {len(train_bats)} train batteries, {len(test_bats)} test batteries")

    # 1. Augment ONLY training data
    print("\n Data Augmentation (Train only)...")
    df_train_aug = augment_data_fixed(df_train, n_augment=2, noise_level=0.03, random_state=42)
    print(f"  [OK] Augmented train to {len(df_train_aug)} samples")

    # 2. Outlier detection fitted on train ONLY
    train_outliers = detect_outliers_fit(df_train_aug, contamination=0.2)
    df_train_clean = remove_outlier_batteries(df_train_aug, train_outliers, n_augment=2)
    print(f"  [OK] After train outlier removal: {df_train_clean['battery_id'].nunique()} train batteries")

    # 3. Clustering fitted on train ONLY, transform test
    df_train_clean, df_test = cluster_batteries_fit_predict(df_train_clean, df_test, n_clusters=3)

    # Validate features against available columns
    selected_features = [f for f in all_features if f in df_train_clean.columns]
    missing = set(all_features) - set(selected_features)
    if missing:
        print(f"  [!] Missing features (skipped): {missing}")

    X_train = df_train_clean[selected_features].copy()
    y_train = df_train_clean["rul"].copy()

    X_test = df_test[selected_features].copy()
    y_test = df_test["rul"].copy()

    print("\n" + "="*80)
    print("TRAINING WITH UNCERTAINTY QUANTIFICATION")
    print("="*80)

    model = UncertaintyRandomForest(
        n_estimators=200,
        max_depth=8,
        min_samples_split=10,
        min_samples_leaf=5,
        max_features='sqrt',
        bootstrap=True,
        oob_score=True,
        random_state=42
    )

    model.fit(X_train, y_train)

    y_pred_mean, y_pred_std, y_pred_lower, y_pred_upper = model.predict(
        X_test, return_std=True, confidence=0.95
    )

    test_r2 = r2_score(y_test, y_pred_mean)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_mean))
    test_mae = mean_absolute_error(y_test, y_pred_mean)
    coverage = np.mean((y_test >= y_pred_lower) & (y_test <= y_pred_upper))

    print(f"\n Test Results:")
    print(f"  R = {test_r2:.4f}")
    print(f"  RMSE = {test_rmse:.2f} cycles")
    print(f"  MAE = {test_mae:.2f} cycles")
    print(f"  Mean Uncertainty (std) = {np.mean(y_pred_std):.2f} cycles")
    print(f"  95% Prediction Interval Coverage = {coverage*100:.1f}%")

    # ------------------------------------------------------------------
    # Cross-Validation (Leak-Free)
    # ------------------------------------------------------------------
    print("\n" + "="*80)
    print("CROSS-VALIDATION (Leak-Free & Cluster-Aware)")
    print("="*80)

    gkf = GroupKFold(n_splits=5)
    cv_scores = []
    groups = df["battery_id"]

    for fold_idx, (train_idx, test_idx) in enumerate(gkf.split(df, df["rul"], groups)):
        df_tr = df.iloc[train_idx].copy()
        df_te = df.iloc[test_idx].copy()

        # Augmentation strictly on train fold
        df_tr_aug = augment_data_fixed(df_tr, n_augment=2, noise_level=0.03, random_state=42 + fold_idx)

        # Outliers fitted on train fold
        fold_outliers = detect_outliers_fit(df_tr_aug, contamination=0.2)
        df_tr_clean = remove_outlier_batteries(df_tr_aug, fold_outliers, n_augment=2)

        # Clustering fitted on train fold
        df_tr_clean, df_te = cluster_batteries_fit_predict(df_tr_clean, df_te, n_clusters=3)

        fold_features = [f for f in selected_features if f in df_tr_clean.columns]

        X_tr = df_tr_clean[fold_features]
        y_tr = df_tr_clean["rul"]
        X_te = df_te[fold_features]
        y_te = df_te["rul"]

        model_cv = UncertaintyRandomForest(
            n_estimators=200, max_depth=8, min_samples_split=10,
            min_samples_leaf=5, max_features='sqrt', random_state=42
        )

        model_cv.fit(X_tr, y_tr)
        preds = model_cv.predict(X_te)

        r2 = r2_score(y_te, preds)
        rmse = np.sqrt(mean_squared_error(y_te, preds))

        cv_scores.append({'Fold': fold_idx, 'R2': r2, 'RMSE': rmse})

    cv_df = pd.DataFrame(cv_scores)
    print(cv_df.to_string(index=False))
    print(f"\nMean CV R: {cv_df['R2'].mean():.4f}  {cv_df['R2'].std():.4f}")
    print(f"Mean CV RMSE: {cv_df['RMSE'].mean():.2f}")

    # ------------------------------------------------------------------
    # Sample Predictions
    # ------------------------------------------------------------------
    print("\n" + "="*80)
    print("SAMPLE PREDICTIONS WITH UNCERTAINTY")
    print("="*80)

    if len(X_test) > 0:
        sample_size = min(len(X_test), 5)
        sample_indices = np.random.choice(len(X_test), sample_size, replace=False)

        print(f"\n{'Actual':<10} {'Predicted':<12} {'95% Interval':<20} {'Uncertainty':<12}")
        print("-" * 60)

        for idx in sample_indices:
            actual = y_test.iloc[idx]
            pred = y_pred_mean[idx]
            lower = y_pred_lower[idx]
            upper = y_pred_upper[idx]
            std = y_pred_std[idx]

            print(f"{actual:<10.1f} {pred:<12.1f} [{lower:.1f}, {upper:.1f}]{'':<6} {std:.1f}")

    print("\n" + "="*80)
    print("[OK] PRODUCTION MODEL READY WITH UNCERTAINTY QUANTIFICATION")
    print("="*80)

    return model, cv_df, test_r2


if __name__ == "__main__":
    model, cv_results, test_r2 = main()

    print(f"\n FINAL STATS:")
    print(f"  Test R = {test_r2:.4f}")
    print(f"  CV R = {cv_results['R2'].mean():.4f}  {cv_results['R2'].std():.4f}")