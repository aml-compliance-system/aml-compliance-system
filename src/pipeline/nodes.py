import os
import uuid

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
import xgboost as xgb

import config
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from customer_deviation import add_customer_deviation_features
from meta_learner import predict_with_meta_learner, aggregate_account_day_features  #update


def preprocessing_node(state: dict) -> dict:
    print("--- LOADING FINAL FEATURE DATASET ---")

    parquet_path = state.get("final_parquet_path", str(config.DEFAULT_PARQUET_PATH))
    absolute_path = os.path.abspath(parquet_path)
    print(f"­ƒöì DEBUG: Looking for file at: {absolute_path}")

    if not os.path.exists(absolute_path):
        error_msg = f"FILE NOT FOUND: The dataset does not exist at {absolute_path}"
        print(f"ÔØî {error_msg}")
        raise FileNotFoundError(error_msg)

    try:
        df = pd.read_parquet(absolute_path)
        print(f"Ô£à Final dataset loaded: {len(df)} transactions.")
        print(f"Ô£à Columns loaded: {len(df.columns)}")
        return {"final_df": df}

    except Exception as e:
        print(f"ÔØî ERROR reading Parquet file: {str(e)}")
        raise e


# ---------------------------------------------------------------
# 2. XGBoost Model Node
# ---------------------------------------------------------------
_XGB_FEATURE_COLS = [
    "Amount Received", "Amount Paid",
    "sender_out_degree", "sender_in_degree", "sender_unique_counterparties",
    "receiver_out_degree", "receiver_in_degree", "receiver_unique_counterparties",
    "sender_receiver_frequency", "bidirectional_relationship",
    "sender_outgoing_count_so_far_wk", "sender_unique_receivers_so_far_wk",
    "outgoing_count_24h", "outgoing_sum_24h", "outgoing_count_72h", "outgoing_sum_72h",
    "sender_total_sent_prev_week", "sender_avg_sent_prev_week", "sender_max_sent_prev_week",
    "sender_outgoing_count_prev_week", "receiver_total_received_prev_week",
    "receiver_avg_received_prev_week", "receiver_max_received_prev_week",
    "receiver_incoming_count_prev_week", "amount_vs_prev_max_diff",
    "amount_vs_prev_max_ratio", "transaction_frequency_diff", "transaction_frequency_ratio",
    "hours_since_last_incoming", "outgoing_to_incoming_ratio",
    "hour_of_day", "currency_mismatch", "same_bank", "payment_format_hash",
]

#update: fixed lookup map so daily batches never shift category IDs
_PAYMENT_FORMAT_MAP = {
    "Reinvestment": 0,
    "Cheque": 1,
    "Credit Card": 2,
    "ACH": 3,
    "Cash": 4,
    "Wire": 5,
    "Bitcoin": 6,
}


def _derive_missing_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the small set of derived columns the trained models expect, if absent."""
    if "hour_of_day" not in df.columns:
        df["hour_of_day"] = (
            pd.to_datetime(df["Timestamp"]).dt.hour if "Timestamp" in df.columns else 0
        )

    if "currency_mismatch" not in df.columns:
        df["currency_mismatch"] = (
            (df["Receiving Currency"] != df["Payment Currency"]).astype(int)
            if {"Receiving Currency", "Payment Currency"}.issubset(df.columns)
            else 0
        )

    if "same_bank" not in df.columns:
        df["same_bank"] = (
            (df["From Bank"] == df["To Bank"]).astype(int)
            if {"From Bank", "To Bank"}.issubset(df.columns)
            else 0
        )

    if "payment_format_hash" not in df.columns:
        #update: deterministic map instead of batch-dependent .cat.codes
        df["payment_format_hash"] = (
            df["Payment Format"].map(_PAYMENT_FORMAT_MAP).fillna(-1).astype(int)
            if "Payment Format" in df.columns
            else 0
        )

    return df


def run_xgboost_model(state: dict) -> dict:
    print("Running optimized XGBoost model with sensitivity tuning")
    try:
        df = _derive_missing_features(state["final_df"].copy())

        if not config.XGBOOST_MODEL_PATH.exists():
            raise FileNotFoundError(f"XGBoost model not found: {config.XGBOOST_MODEL_PATH}")

        model = xgb.Booster()
        model.load_model(str(config.XGBOOST_MODEL_PATH))

        X = df[_XGB_FEATURE_COLS].copy()
        dmatrix = xgb.DMatrix(X, feature_names=_XGB_FEATURE_COLS)

        raw_probabilities = np.asarray(model.predict(dmatrix), dtype=np.float32)

        if len(raw_probabilities) != len(df):
            raise ValueError(f"XGBoost prediction length mismatch: {len(raw_probabilities)} predictions for {len(df)} transactions.")
        if not np.isfinite(raw_probabilities).all():
            raise ValueError("XGBoost produced non-finite probabilities.")

        probabilities = np.clip(raw_probabilities * 1.2, 0.0, 1.0).astype(np.float32)

        print(
            f"Optimized XGBoost scoring complete | rows={len(probabilities)} | "
            f"min={probabilities.min():.6f} | mean={probabilities.mean():.6f} | "
            f"max={probabilities.max():.6f}"
        )

        return {"ml_probabilities": {"xgb_prob": probabilities.tolist()}}

    except Exception:
        print("XGBoost node failed")
        raise


# ---------------------------------------------------------------
# 3. Anomaly Model Node
# ---------------------------------------------------------------
def run_anomaly_model(state: dict) -> dict:
    print("--- RUNNING AUTOENCODER ANOMALY DETECTION ---")

    try:
        df = state["final_df"].copy()

        model_path = config.AUTOENCODER_MODEL_DIR / config.AUTOENCODER_MODEL_FILE
        bundle_path = config.AUTOENCODER_MODEL_DIR / config.AUTOENCODER_BUNDLE_FILE

        if not model_path.exists():
            raise FileNotFoundError(f"Autoencoder model not found: {model_path}")
        if not bundle_path.exists():
            raise FileNotFoundError(f"Autoencoder preprocessing bundle not found: {bundle_path}")

        model = tf.keras.models.load_model(model_path, compile=False, safe_mode=False)
        bundle = joblib.load(bundle_path)

        model_raw_features = bundle["model_raw_features"]
        missing = [c for c in model_raw_features if c not in df.columns]
        if missing:
            raise ValueError(f"Autoencoder missing required Final dataset features: {missing}")

        work = df[model_raw_features].copy()

        work["no_previous_incoming"] = (
            pd.to_numeric(work["hours_since_last_incoming"], errors="coerce").isna().astype("float32")
        )

        amount_ratio = pd.to_numeric(work["amount_vs_prev_max_ratio"], errors="coerce")
        frequency_ratio = pd.to_numeric(work["transaction_frequency_ratio"], errors="coerce")
        work["undefined_history_ratio"] = (
            (amount_ratio.isna() | frequency_ratio.isna()).astype("float32")
        )

        continuous_features = bundle["continuous_features"]
        continuous = (
            work[continuous_features]
            .apply(pd.to_numeric, errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
        )

        imputed = bundle["continuous_imputer"].transform(continuous)
        continuous_processed = pd.DataFrame(imputed, columns=continuous_features, index=work.index)

        clip_lower, clip_upper = bundle["clip_lower"], bundle["clip_upper"]
        for col in continuous_features:
            continuous_processed[col] = continuous_processed[col].clip(
                lower=clip_lower[col], upper=clip_upper[col]
            )

        transformed = bundle["quantile_transformer"].transform(continuous_processed[continuous_features])
        transformed_df = pd.DataFrame(transformed, columns=continuous_features, index=work.index)

        transformed_df["bidirectional_relationship"] = (
            pd.to_numeric(work["bidirectional_relationship"], errors="coerce")
            .fillna(0.0).clip(0.0, 1.0).astype("float32")
        )
        transformed_df["no_previous_incoming"] = work["no_previous_incoming"].astype("float32")
        transformed_df["undefined_history_ratio"] = work["undefined_history_ratio"].astype("float32")

        active_features = bundle["active_model_features"]
        X = transformed_df[active_features].to_numpy(dtype=np.float32)

        expected_width = model.input_shape[-1]
        if X.shape[1] != expected_width:
            raise ValueError(f"Autoencoder expected {expected_width} features but received {X.shape[1]}.")

        reconstructed = model.predict(X, batch_size=4096, verbose=0)
        feature_errors = np.square(X - reconstructed)

        feature_refs = bundle["feature_error_references"]
        feature_percentiles = np.empty_like(feature_errors, dtype=np.float32)
        for j, reference in enumerate(feature_refs):
            reference = np.asarray(reference)
            feature_percentiles[:, j] = (
                np.searchsorted(reference, feature_errors[:, j], side="right") / len(reference)
            )

        transaction_raw_score = feature_percentiles.mean(axis=1)

        transaction_reference = np.asarray(bundle["transaction_score_reference"])
        anomaly_scores = (
            np.searchsorted(transaction_reference, transaction_raw_score, side="right")
            / len(transaction_reference)
        ).astype(np.float32)
        print(
            f"Autoencoder scoring complete | rows={len(anomaly_scores)} | "
            f"min={anomaly_scores.min():.6f} | mean={anomaly_scores.mean():.6f} | "
            f"max={anomaly_scores.max():.6f}"
        )

        return {"ml_probabilities": {"anomaly_score": anomaly_scores.tolist()}}

    except Exception:
        print("Autoencoder node failed")
        raise


# ---------------------------------------------------------------
# 4. Behavioral Model Node
# ---------------------------------------------------------------
_BEH_DRIFT_RATE = 1.2
_BEH_MAD_SCALE = 1.25
_BEH_Z_SATURATION = 4.0
_BEH_SYNERGY_MULTIPLIER = 1.4
_BEH_SYNERGY_THRESHOLD = 0.5


def run_behavioral_model(state: dict) -> dict:
    print("Running sharpened behavioral risk model with dynamic MAD scaling")
    df = state["final_df"].copy()

    required = [
        "Amount Paid", "amount_vs_prev_max_ratio", "transaction_frequency_ratio",
        "outgoing_count_24h", "outgoing_count_72h",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Behavioral model missing required features: {missing}")

    def numeric(col):
        return pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)

    amount_ratio = numeric("amount_vs_prev_max_ratio")
    amount_excess = (amount_ratio - 1.0).clip(lower=0.0)
    amount_drift_score = (
        (1.0 - np.exp(-amount_excess * _BEH_DRIFT_RATE))
        .where(amount_ratio > 0, 0.0)
        .fillna(0.0).clip(0.0, 1.0)
    )

    freq_ratio = numeric("transaction_frequency_ratio")
    frequency_excess = (freq_ratio - 1.0).clip(lower=0.0)
    frequency_drift_score = (
        (1.0 - np.exp(-frequency_excess * _BEH_DRIFT_RATE))
        .where(freq_ratio > 0, 0.0)
        .fillna(0.0).clip(0.0, 1.0)
    )

    amount_paid = numeric("Amount Paid").fillna(0.0).clip(lower=0.0)
    log_amount = np.log1p(amount_paid)
    peer_group = (
        df["Payment Format"].fillna("UNKNOWN").astype(str)
        if "Payment Format" in df.columns
        else pd.Series("GLOBAL", index=df.index)
    )

    peer_df = pd.DataFrame({"group": peer_group, "value": log_amount})
    grouped = peer_df.groupby("group")["value"]
    group_size = grouped.transform("size")
    group_median = grouped.transform("median")
    group_mad = (peer_df["value"] - group_median).abs().groupby(peer_df["group"]).transform("median")

    global_median = float(np.nanmedian(log_amount))
    global_mad = float(np.nanmedian(np.abs(log_amount - global_median)))
    global_scale = max(_BEH_MAD_SCALE * global_mad, 1e-6)

    use_global = (group_size < config.MIN_PEER_GROUP_SIZE) | (group_mad <= 1e-9) | group_mad.isna()
    center = group_median.where(~use_global, global_median)
    scale = (_BEH_MAD_SCALE * group_mad).where(~use_global, global_scale)

    robust_z = ((log_amount - center) / scale).clip(lower=0.0)
    peer_score = (robust_z / _BEH_Z_SATURATION).clip(0.0, 1.0).fillna(0.0)

    count_24h = numeric("outgoing_count_24h").fillna(0.0).clip(lower=0.0)
    count_72h = numeric("outgoing_count_72h").fillna(0.0).clip(lower=0.0)
    recent_share = count_24h / count_72h.replace(0, np.nan)
    velocity_score = (
        ((recent_share - (1.0 / 3.0)) / (2.0 / 3.0)).clip(0.0, 1.0).fillna(0.0)
    )

    raw_behavioral = (
        config.AMOUNT_DRIFT_WEIGHT * amount_drift_score
        + config.FREQUENCY_DRIFT_WEIGHT * frequency_drift_score
        + config.PEER_GROUP_WEIGHT * peer_score
        + config.VELOCITY_WEIGHT * velocity_score
    )
    synergy_mask = (
        (amount_drift_score > _BEH_SYNERGY_THRESHOLD) & (velocity_score > _BEH_SYNERGY_THRESHOLD)
    )
    raw_behavioral = raw_behavioral.mask(synergy_mask, raw_behavioral * _BEH_SYNERGY_MULTIPLIER)

    behavioral_scores = np.clip(np.asarray(raw_behavioral, dtype=np.float32), 0.0, 1.0)

    if len(behavioral_scores) != len(df):
        raise RuntimeError("Behavioral score count does not match transaction count.")
    if not np.isfinite(behavioral_scores).all():
        raise RuntimeError("Behavioral model produced invalid scores.")

    print(
        f"Behavioral model scored {len(behavioral_scores)} transactions | "
        f"range={behavioral_scores.min():.4f}-{behavioral_scores.max():.4f} | "
        f"mean={behavioral_scores.mean():.4f}"
    )

    return {"ml_probabilities": {"behavioral_score": behavioral_scores.tolist()}}


# ---------------------------------------------------------------
# 5. Parallel Structural Graph Extraction Node
# ---------------------------------------------------------------
#update: decoupled from ml_probabilities so it runs concurrently with base models
def graph_context_node(state: dict) -> dict:
    print("Running parallel structural graph extraction with pattern detection")

    df = state["final_df"].copy()
    date_col = "Transaction_Date" if "Transaction_Date" in df.columns else "Timestamp"
    df["_graph_date"] = pd.to_datetime(df[date_col], errors="coerce").dt.normalize()

    amount_col = "Amount Paid" if "Amount Paid" in df.columns else "Amount Received"
    df["_clean_amount"] = (
        pd.to_numeric(df[amount_col], errors="coerce").fillna(0.0).clip(lower=0.0)
        if amount_col in df.columns
        else 1.0
    )

    currency_col = (
        "Payment Currency" if "Payment Currency" in df.columns
        else ("Receiving Currency" if "Receiving Currency" in df.columns else None)
    )
    df["_currency"] = df[currency_col].fillna("UNKNOWN").astype(str) if currency_col else "UNKNOWN"

    # All active accounts on each day (both sender and receiver)
    sender_accounts = df[["_graph_date", "Account"]].dropna().rename(columns={"_graph_date": "graph_date"})
    receiver_accounts = (
        df[["_graph_date", "Account_duplicated_0"]]
        .dropna()
        .rename(columns={"_graph_date": "graph_date", "Account_duplicated_0": "Account"})
    )
    account_results = pd.concat([sender_accounts, receiver_accounts], ignore_index=True).drop_duplicates()

    edges = df[df["Account"] != df["Account_duplicated_0"]][
        ["_graph_date", "Account", "Account_duplicated_0", "_clean_amount", "_currency"]
    ].copy()
    edges.columns = ["graph_date", "sender", "receiver", "amount", "currency"]

    # Unique counterparties in BOTH directions for accurate hub/super-node shielding
    out_peers = edges[["graph_date", "sender", "receiver"]].rename(columns={"sender": "Account", "receiver": "peer"})
    in_peers = edges[["graph_date", "receiver", "sender"]].rename(columns={"receiver": "Account", "sender": "peer"})
    daily_degree = (
        pd.concat([out_peers, in_peers], ignore_index=True)
        .drop_duplicates()
        .groupby(["graph_date", "Account"])["peer"]
        .nunique()
        .reset_index(name="daily_degree")
    )

    # Bidirectional Relationships (Layering Indicator)
    edge_pairs = edges.groupby(["graph_date", "sender", "receiver"], as_index=False)["amount"].sum()
    reverse_pairs = edge_pairs[["graph_date", "sender", "receiver"]].rename(
        columns={"sender": "receiver", "receiver": "sender"}
    )
    bidirectional = edge_pairs.merge(reverse_pairs, on=["graph_date", "sender", "receiver"], how="inner")

    bidir_all = pd.concat(
        [
            bidirectional[["graph_date", "sender"]].rename(columns={"sender": "Account"}),
            bidirectional[["graph_date", "receiver"]].rename(columns={"receiver": "Account"}),
        ],
        ignore_index=True,
    ).drop_duplicates()
    bidir_counts = bidir_all.groupby(["graph_date", "Account"]).size().reset_index(name="bidir_count")

    # Fan-In / Fan-Out (Mule Detection)
    out_degree = edges.groupby(["graph_date", "sender"])["receiver"].nunique().reset_index(name="out_degree").rename(columns={"sender": "Account"})
    in_degree = edges.groupby(["graph_date", "receiver"])["sender"].nunique().reset_index(name="in_degree").rename(columns={"receiver": "Account"})
    degree_df = out_degree.merge(in_degree, on=["graph_date", "Account"], how="outer").fillna(0)

    fan_mask = (
        degree_df["in_degree"].between(5, 50) & degree_df["out_degree"].between(5, 50)
    )
    fan_pattern_accounts = degree_df.loc[fan_mask, ["graph_date", "Account", "in_degree", "out_degree"]].copy()
    fan_pattern_accounts["fan_score"] = (
        (fan_pattern_accounts["in_degree"] * fan_pattern_accounts["out_degree"]) / 2500.0
    ).clip(0.0, 1.0)

    account_results = (
        account_results
        .merge(daily_degree, on=["graph_date", "Account"], how="left")
        .merge(bidir_counts, on=["graph_date", "Account"], how="left")
        .merge(fan_pattern_accounts[["graph_date", "Account", "fan_score"]], on=["graph_date", "Account"], how="left")
    )
    account_results["daily_degree"] = account_results["daily_degree"].fillna(1.0)
    account_results["bidir_count"] = account_results["bidir_count"].fillna(0.0)
    account_results["fan_score"] = account_results["fan_score"].fillna(0.0)

    print(
        f"Structural Graph | nodes={len(account_results)} | "
        f"Bidir={int((account_results['bidir_count'] > 0).sum())} | "
        f"Fan={int((account_results['fan_score'] > 0).sum())}"
    )

    return {
        "subgraph_data": {
            "account_results": account_results,
            "edges": edges,
            "investigation_threshold": float(config.INVESTIGATION_THRESHOLD),
        }
    }


#update: shared multi-hop seed propagation executed once ML scores + graph topology join
def propagate_seed_hops(account_results: pd.DataFrame, edges: pd.DataFrame) -> pd.DataFrame:
    """Compute base_risk, high-risk seeds, 1-3 hop exposure, and graph_penalty."""
    res = account_results.copy()

    weighted_mean = (
        config.XGB_WEIGHT * res["xgb_prob"]
        + config.ANOMALY_WEIGHT * res["anomaly_score"]
        + config.BEHAVIORAL_WEIGHT * res["behavioral_score"]
    )
    max_single_signal = res[["xgb_prob", "anomaly_score", "behavioral_score"]].max(axis=1)
    base_risk = np.where(
        (res[["xgb_prob", "anomaly_score", "behavioral_score"]] > 0.3).sum(axis=1) >= 2,
        np.maximum(weighted_mean, max_single_signal * 0.85),
        weighted_mean,
    )
    pattern_boost = (
        (res["bidir_count"] > 0).astype(float) * 0.08 + res["fan_score"] * 0.10
    ).clip(0.0, 0.20)
    res["base_risk"] = np.clip(base_risk + pattern_boost, 0.0, 1.0)

    MAX_NORMAL_DEGREE = 50
    res["is_high_risk_seed"] = (
        (res["base_risk"] > config.SEED_THRESHOLD) & (res["daily_degree"] <= MAX_NORMAL_DEGREE)
    )
    seeds = (
        res.loc[res["is_high_risk_seed"], ["graph_date", "Account"]]
        .drop_duplicates()
        .rename(columns={"Account": "Seed_Account"})
    )

    # HOP 1: Direct Exposure
    seed_send = edges.merge(seeds, left_on=["graph_date", "sender"], right_on=["graph_date", "Seed_Account"])
    hop1_receivers = seed_send[["graph_date", "receiver", "Seed_Account", "amount"]].rename(columns={"receiver": "Account"})

    seed_recv = edges.merge(seeds, left_on=["graph_date", "receiver"], right_on=["graph_date", "Seed_Account"])
    hop1_senders = seed_recv[["graph_date", "sender", "Seed_Account", "amount"]].rename(columns={"sender": "Account"})

    hop1_all = pd.concat([hop1_receivers, hop1_senders], ignore_index=True)
    hop1_stats = hop1_all.groupby(["graph_date", "Account"], as_index=False).agg(
        hop1_count=("Seed_Account", "nunique"),
        total_volume=("amount", "sum"),
    )
    hop1_stats["volume_factor"] = (np.log1p(hop1_stats["total_volume"]) / 10.0).clip(0.5, 1.5)

    # HOP 2: Indirect Exposure
    hop1_unique = hop1_all[["graph_date", "Account"]].drop_duplicates().rename(columns={"Account": "Hop1_Account"})
    hop2_all = pd.concat(
        [
            edges.merge(hop1_unique, left_on=["graph_date", "sender"], right_on=["graph_date", "Hop1_Account"])[
                ["graph_date", "receiver", "Hop1_Account"]
            ].rename(columns={"receiver": "Account"}),
            edges.merge(hop1_unique, left_on=["graph_date", "receiver"], right_on=["graph_date", "Hop1_Account"])[
                ["graph_date", "sender", "Hop1_Account"]
            ].rename(columns={"sender": "Account"}),
        ],
        ignore_index=True,
    )
    hop2_counts = hop2_all.groupby(["graph_date", "Account"], as_index=False)["Hop1_Account"].nunique().rename(
        columns={"Hop1_Account": "hop2_count"}
    )

    # HOP 3: Tertiary Exposure
    hop2_unique = hop2_all[["graph_date", "Account"]].drop_duplicates().rename(columns={"Account": "Hop2_Account"})
    hop3_all = pd.concat(
        [
            edges.merge(hop2_unique, left_on=["graph_date", "sender"], right_on=["graph_date", "Hop2_Account"])[
                ["graph_date", "receiver", "Hop2_Account"]
            ].rename(columns={"receiver": "Account"}),
            edges.merge(hop2_unique, left_on=["graph_date", "receiver"], right_on=["graph_date", "Hop2_Account"])[
                ["graph_date", "sender", "Hop2_Account"]
            ].rename(columns={"sender": "Account"}),
        ],
        ignore_index=True,
    )
    hop3_counts = hop3_all.groupby(["graph_date", "Account"], as_index=False)["Hop2_Account"].nunique().rename(
        columns={"Hop2_Account": "hop3_count"}
    )

    res = (
        res
        .merge(hop1_stats, on=["graph_date", "Account"], how="left")
        .merge(hop2_counts, on=["graph_date", "Account"], how="left")
        .merge(hop3_counts, on=["graph_date", "Account"], how="left")
    )
    for col, default in [
        ("hop1_count", 0.0),
        ("hop2_count", 0.0),
        ("hop3_count", 0.0),
        ("total_volume", 0.0),
        ("volume_factor", 1.0),
    ]:
        res[col] = res[col].fillna(default)

    res.loc[res["hop1_count"] > 0, "hop2_count"] = 0.0
    res.loc[res["hop2_count"] > 0, "hop3_count"] = 0.0
    res["received_from_high_risk"] = res["hop1_count"] > 0

    res["graph_penalty"] = (
        (res["hop1_count"] * config.GRAPH_RECEIVING_PENALTY * res["volume_factor"])
        + (res["hop2_count"] * config.GRAPH_INDIRECT_PENALTY)
        + (res["hop3_count"] * config.GRAPH_INDIRECT_PENALTY * config.TERTIARY_PENALTY_FACTOR)
        + (res["bidir_count"] * config.BIDIR_PENALTY)
        + (res["fan_score"] * config.FAN_BOOST)
    ).clip(upper=config.GRAPH_PENALTY_CAP)

    # Build direct 1-hop seed exposure table with actual source currency
    currency_col = "currency" if "currency" in edges.columns else None
    keep_cols = ["graph_date", "sender", "receiver", "amount"] + ([currency_col] if currency_col else [])
    exposure_in = seed_send[keep_cols].rename(
        columns={"sender": "high_risk_sender", "receiver": "exposed_receiver", "amount": "Amount Paid"}
    )
    exposure_out = seed_recv[keep_cols].rename(
        columns={"sender": "high_risk_sender", "receiver": "exposed_receiver", "amount": "Amount Paid"}
    )
    evidence_df = pd.concat([exposure_in, exposure_out], ignore_index=True).drop_duplicates()
    if "currency" not in evidence_df.columns:
        evidence_df["currency"] = "UNKNOWN"
    res.attrs["exposure_evidence"] = evidence_df

    return res


# ---------------------------------------------------------------
# 6. Meta-Learner Node (Fan-In Fusion + Stacking)
# ---------------------------------------------------------------
def meta_learner_node(state: dict) -> dict:
    """
    Combine parallel base model scores + structural graph features + customer
    deviation features using the trained stacking meta-learner.
    """
    print("--- RUNNING STACKING META-LEARNER ---")

    subgraph = state["subgraph_data"]  #update
    account_results = subgraph["account_results"].copy()
    edges = subgraph["edges"]  #update

    df = state["final_df"].copy()
    date_col = "Transaction_Date" if "Transaction_Date" in df.columns else "Timestamp"
    df["_graph_date"] = pd.to_datetime(df[date_col], errors="coerce").dt.normalize()

    ml_probs = state.get("ml_probabilities", {})
    for score_name in ["xgb_prob", "anomaly_score", "behavioral_score"]:
        values = ml_probs.get(score_name)
        if values is None:
            raise ValueError(f"Meta-learner missing model score in state: {score_name}")
        df[score_name] = (
            pd.to_numeric(pd.Series(values, index=df.index), errors="coerce")
            .replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(0.0, 1.0)
        )

    #update: aggregate across BOTH sender and receiver accounts
    account_scores = aggregate_account_day_features(df, date_col="_graph_date").rename(
        columns={"_graph_date": "graph_date"}
    )

    account_results = account_results.merge(
        account_scores,
        on=["graph_date", "Account"],
        how="left",
        suffixes=("", "_drop"),
    )

    deviation_cols = [
        "amount_vs_own_mean",
        "amount_vs_own_median",
        "amount_zscore_vs_own",
        "velocity_vs_own_avg",
    ]
    for col in ["xgb_prob", "anomaly_score", "behavioral_score"] + deviation_cols:
        if col not in account_results.columns:
            account_results[col] = 0.0
        else:
            account_results[col] = pd.to_numeric(account_results[col], errors="coerce").fillna(0.0)

    if "Account_drop" in account_results.columns:
        account_results = account_results.drop(columns=["Account_drop"])

    #update: compute base_risk, 1-3 hop seed exposure, and graph_penalty after parallel join
    account_results = propagate_seed_hops(account_results, edges)
    exposure_evidence = account_results.attrs.get(
        "exposure_evidence",
        pd.DataFrame(columns=["graph_date", "high_risk_sender", "exposed_receiver", "Amount Paid", "currency"]),
    )

    try:
        scored_df = predict_with_meta_learner(account_results)
        account_results["meta_score"] = scored_df["meta_learner_score"]

        print(
            f"Meta-learner complete | min={account_results['meta_score'].min():.4f} | "
            f"mean={account_results['meta_score'].mean():.4f} | max={account_results['meta_score'].max():.4f}"
        )
    except FileNotFoundError as e:
        print(f"ÔÜá´©Å  {e}")
        print("   Falling back to base_risk + graph_penalty")
        account_results["meta_score"] = (
            account_results["base_risk"] + account_results["graph_penalty"]
        ).clip(0.0, 1.0)  #update

    account_results["final_risk_score"] = account_results["meta_score"].clip(0.0, 1.0)
    account_results["investigation_flag"] = (
        account_results["final_risk_score"] >= config.INVESTIGATION_THRESHOLD
    )  #update

    numeric_cols = account_results.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        account_results[col] = (
            pd.to_numeric(account_results[col], errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
        )
    for bool_col in ["investigation_flag", "is_high_risk_seed", "received_from_high_risk"]:
        account_results[bool_col] = account_results[bool_col].astype(bool)

    seeds_records = account_results.loc[account_results["is_high_risk_seed"], ["graph_date", "Account"]].copy()
    seeds_records["graph_date"] = seeds_records["graph_date"].astype(str)

    if os.environ.get("FINDETECT_SAVE_TUNING_SCORES") == "1" and "Is Laundering" in state["final_df"].columns:
        df[["_graph_date", "Account", "Account_duplicated_0",
            "xgb_prob", "anomaly_score", "behavioral_score"]] \
            .assign(is_laundering=state["final_df"]["Is Laundering"].astype(int).values) \
            .to_parquet(config.REPO_ROOT / "scores_for_tuning.parquet")

    return {
        "subgraph_data": {
            "account_results": account_results,
            "high_risk_seeds": seeds_records.to_dict(orient="records"),
            "investigation_threshold": float(config.INVESTIGATION_THRESHOLD),
            "exposure_evidence": exposure_evidence,  #update: populated 1-hop seed transfers
        }
    }


# ---------------------------------------------------------------
# 7. Risk Agent Node (Deterministic Queue Filtering & Tiering)
# ---------------------------------------------------------------
def risk_agent_node(state: dict) -> dict:
    print("--- RUNNING RISK AGENT ---")

    graph_data = state.get("subgraph_data", {})
    account_results = graph_data.get("account_results")

    if account_results is None:
        raise ValueError("Risk Agent did not receive account_results from the meta-learner node.")
    if not isinstance(account_results, pd.DataFrame):
        raise TypeError("subgraph_data['account_results'] must be a pandas DataFrame.")

    results = account_results.copy()

    required = [
        "graph_date", "Account", "base_risk", "graph_penalty",
        "final_risk_score", "investigation_flag",
    ]
    missing = [c for c in required if c not in results.columns]
    if missing:
        raise ValueError(f"Risk Agent missing upstream outputs: {missing}")

    results["final_risk_score"] = (
        pd.to_numeric(results["final_risk_score"], errors="coerce").fillna(0.0).clip(0.0, 1.0)
    )

    investigation_threshold = float(
        graph_data.get("investigation_threshold", config.INVESTIGATION_THRESHOLD)
    )
    results["investigation_flag"] = results["final_risk_score"] >= investigation_threshold

    flagged_accounts = results[results["investigation_flag"]].copy()
    initial_queue_size = len(flagged_accounts)

    if "base_risk" in flagged_accounts.columns:
        flagged_accounts = flagged_accounts[flagged_accounts["base_risk"] >= 0.05]
        print(f"Filter 1 (base_risk >= 0.05): {initial_queue_size} ÔåÆ {len(flagged_accounts)}")

    if "hop1_count" in flagged_accounts.columns:
        has_anomaly = "anomaly_score" in flagged_accounts.columns
        if has_anomaly:
            flagged_accounts = flagged_accounts[
                (flagged_accounts["hop1_count"] >= 1) |
                (flagged_accounts["base_risk"] >= 0.12) |
                (flagged_accounts["anomaly_score"] >= 0.55) |
                (flagged_accounts["behavioral_score"] >= 0.35)
            ]
            print(f"Filter 2 (permissive signal check): ÔåÆ {len(flagged_accounts)}")

    flagged_accounts = flagged_accounts[flagged_accounts["final_risk_score"] >= investigation_threshold]
    print(f"Filter 3 (final_risk_score >= {investigation_threshold}): ÔåÆ {len(flagged_accounts)}")

    final_queue_size = len(flagged_accounts)
    reduction_pct = ((initial_queue_size - final_queue_size) / initial_queue_size * 100) if initial_queue_size > 0 else 0
    print(f"Hard Rule Filters: Queue reduced {initial_queue_size} ÔåÆ {final_queue_size} ({reduction_pct:.1f}% reduction)")

    flagged_accounts["investigation_tier"] = np.select(
        [
            flagged_accounts["final_risk_score"] >= config.TIER_1_THRESHOLD,
            flagged_accounts["final_risk_score"] >= config.TIER_2_THRESHOLD,
        ],
        ["TIER_1_HIGH", "TIER_2_MEDIUM"],
        default="TIER_3_LOW",
    )

    flagged_accounts["risk_label"] = flagged_accounts["investigation_tier"]
    flagged_accounts = flagged_accounts.sort_values(by="final_risk_score", ascending=False).reset_index(drop=True)

    tier_counts = flagged_accounts["investigation_tier"].value_counts()
    print(
        f"Tiered Queue | TIER_1_HIGH: {tier_counts.get('TIER_1_HIGH', 0)} | "
        f"TIER_2_MEDIUM: {tier_counts.get('TIER_2_MEDIUM', 0)} | "
        f"TIER_3_LOW: {tier_counts.get('TIER_3_LOW', 0)}"
    )

    filtered_flags = flagged_accounts[["graph_date", "Account"]].copy()
    filtered_flags["investigation_flag"] = True

    results = results.drop(columns=["investigation_flag", "investigation_tier"], errors="ignore")
    results = results.merge(filtered_flags, on=["graph_date", "Account"], how="left")
    results["investigation_flag"] = results["investigation_flag"].fillna(False).astype(bool)

    tier_info = flagged_accounts[["graph_date", "Account", "investigation_tier"]].copy()
    results = results.merge(tier_info, on=["graph_date", "Account"], how="left")
    results["investigation_tier"] = results["investigation_tier"].fillna("NOT_FLAGGED")

    results["risk_label"] = np.select(
        [results["investigation_flag"], results["final_risk_score"] >= config.MEDIUM_RISK_THRESHOLD],
        ["High Risk", "Medium Risk"],
        default="Low Risk",
    )

    high_count = int((results["risk_label"] == "High Risk").sum())
    med_count = int((results["risk_label"] == "Medium Risk").sum())
    low_count = int((results["risk_label"] == "Low Risk").sum())

    print(
        f"Risk agent results | high={high_count} | medium={med_count} | "
        f"low={low_count} | routed for investigation={len(flagged_accounts)}"
    )
    flagged_accounts["graph_date"] = flagged_accounts["graph_date"].astype(str)
    return {
        "risk_scores": results,
        "final_insights": flagged_accounts.to_dict(orient="records"),
    }


# ---------------------------------------------------------------
# 8. Deterministic Batch SAR Summary Node (Retires legacy LLM.py)
# ---------------------------------------------------------------
#update: self-contained deterministic formatter preserving source currency (replaces LLM.py)
def _format_batch_sar_summary(structured_case: dict) -> str:
    case_id = structured_case.get("case_id", "CASE-UNKNOWN")
    customer = structured_case.get("customer", {})
    cust_id = customer.get("customer_id", "N/A")
    name = customer.get("name_masked", "Redacted Entity")
    segment = customer.get("segment", "Transaction Monitoring")
    risk_score = float(structured_case.get("risk_score", 0.0))
    risk_tier = structured_case.get("risk_tier", "UNKNOWN")

    reason_codes = structured_case.get("reason_codes", [])
    rc_text = (
        "\n".join(
            f"- `{rc.get('code', 'RC-UNKNOWN')}`: {rc.get('description', 'No description')}"
            for rc in reason_codes
        )
        if reason_codes
        else "- No reason codes recorded."
    )

    model_scores = structured_case.get("model_scores", {})
    base_risk = float(model_scores.get("combined_base_risk", 0.0))
    graph_features = structured_case.get("graph_features", {})
    graph_penalty = float(graph_features.get("graph_penalty", 0.0))
    is_seed = bool(graph_features.get("is_high_risk_seed", False))
    received_from_high_risk = bool(graph_features.get("received_from_high_risk", False))
    graph_date = graph_features.get("graph_date", "N/A")

    transactions = structured_case.get("transactions", [])
    tx_lines = []
    for tx in transactions:
        ts = tx.get("timestamp", graph_date)
        from_acc = tx.get("from_account", "N/A")
        to_acc = tx.get("to_account", "N/A")
        amount = float(tx.get("amount", tx.get("amount_sar", 0.0)))
        currency = tx.get("currency", "UNKNOWN")
        direction = tx.get("direction", "unknown")
        tx_lines.append(
            f"- {direction.title()} transaction of {amount:,.2f} {currency} "
            f"from {from_acc} to {to_acc} on {ts}."
        )
    tx_text = "\n".join(tx_lines) if tx_lines else "- No direct 1-hop seed exposure transaction recorded."

    return (
        f"**Case & Entity Overview**:\n"
        f"- **Case ID**: {case_id}\n"
        f"- **Customer**: {cust_id} ({name}) | Segment: {segment}\n"
        f"- **Graph Date**: {graph_date}\n"
        f"- **Risk Assessment**: Score {risk_score:.3f} (Tier: {risk_tier})\n\n"
        f"**Triggered Reason Codes**:\n{rc_text}\n\n"
        f"**Risk & Graph Intelligence**:\n"
        f"- **Combined Base ML Risk**: {base_risk:.3f}\n"
        f"- **Graph Penalty**: {graph_penalty:.3f}\n"
        f"- **Original High-Risk Seed**: {is_seed}\n"
        f"- **Received Directly From High-Risk Seed**: {received_from_high_risk}\n\n"
        f"**Observed Financial / Network Evidence**:\n{tx_text}\n\n"
        f"**Data Limitations**:\n"
        f"- Risk is generated from the FINDETECT account/day pipeline.\n"
        f"- Amounts are reported in their source currency without FX conversion.\n"
        f"- A graph connection is a risk indicator and does not by itself establish money laundering.\n\n"
        f"Notice: This is an automated preliminary risk analysis generated for investigator decision-support and requires manual human review."
    )


def llm_api_node(state: dict) -> dict:
    print("--- BUILDING ACCOUNT/DAY SAR CASES ---")

    alerts = state.get("final_insights", [])
    graph_data = state.get("subgraph_data", {})

    if not alerts:
        print("No investigation-level accounts detected ÔÇö skipping SAR generation.")
        return {"sar_reports": []}

    exposure_evidence = graph_data.get("exposure_evidence")
    if exposure_evidence is None:
        exposure_evidence = pd.DataFrame(
            columns=["graph_date", "high_risk_sender", "exposed_receiver", "Amount Paid", "currency"]
        )
    elif not isinstance(exposure_evidence, pd.DataFrame):
        exposure_evidence = pd.DataFrame(exposure_evidence)

    if not exposure_evidence.empty:
        exposure_evidence = exposure_evidence.copy()
        exposure_evidence["graph_date"] = (
            pd.to_datetime(exposure_evidence["graph_date"], errors="coerce").dt.normalize()
        )

    alerts = sorted(alerts, key=lambda x: x.get("final_risk_score", 0.0), reverse=True)

    MAX_REPORTS = 25
    top_alerts = alerts[:MAX_REPORTS]

    print(f"Detected {len(alerts)} alerts. Generating SARs for the top {len(top_alerts)} highest-risk cases...")

    sar_reports = []

    for alert in top_alerts:
        account = alert["Account"]
        graph_date = pd.to_datetime(alert["graph_date"], errors="coerce")

        if pd.isna(graph_date):
            graph_date_str, normalized_date = "N/A", None
        else:
            normalized_date = graph_date.normalize()
            graph_date_str = normalized_date.strftime("%Y-%m-%d")

        reason_codes = []
        if bool(alert.get("is_high_risk_seed", False)):
            reason_codes.append({
                "code": "RC-ML-SEED",
                "description": "Account exceeded the combined ML high-risk seed threshold",
            })
        if bool(alert.get("received_from_high_risk", False)):
            reason_codes.append({
                "code": "RC-GRAPH-1HOP",
                "description": "Account received funds directly from an original high-risk seed",
            })
        if not reason_codes:
            reason_codes.append({
                "code": "RC-RISK-THRESHOLD",
                "description": "Account crossed the operational investigation risk threshold",
            })

        transactions = []
        if normalized_date is not None and not exposure_evidence.empty:
            same_day = exposure_evidence["graph_date"] == normalized_date

            incoming = exposure_evidence[same_day & (exposure_evidence["exposed_receiver"] == account)]
            for _, row in incoming.iterrows():
                amount = row.get("Amount Paid", 0.0)
                amount = 0.0 if pd.isna(amount) else float(amount)
                transactions.append({
                    "timestamp": graph_date_str,
                    "from_account": row["high_risk_sender"],
                    "to_account": row["exposed_receiver"],
                    "amount": amount,  #update: source amount + currency instead of hardcoded SAR
                    "currency": str(row.get("currency") or "UNKNOWN"),
                    "direction": "inbound graph exposure",
                })

            outgoing = exposure_evidence[same_day & (exposure_evidence["high_risk_sender"] == account)]
            for _, row in outgoing.iterrows():
                amount = row.get("Amount Paid", 0.0)
                amount = 0.0 if pd.isna(amount) else float(amount)
                transactions.append({
                    "timestamp": graph_date_str,
                    "from_account": row["high_risk_sender"],
                    "to_account": row["exposed_receiver"],
                    "amount": amount,  #update
                    "currency": str(row.get("currency") or "UNKNOWN"),
                    "direction": "outbound seed exposure",
                })

        structured_case = {
            "case_id": f"CASE-{uuid.uuid4().hex[:8].upper()}",
            "customer": {
                "customer_id": account,
                "name_masked": "Redacted Entity",
                "segment": "Transaction Monitoring Batch",
            },
            "risk_score": round(float(alert["final_risk_score"]), 6),
            "risk_tier": alert.get("risk_label", "High Risk").upper().replace(" ", "_"),
            "reason_codes": reason_codes,
            "model_scores": {
                "combined_base_risk": round(float(alert.get("base_risk", 0.0)), 6),
            },
            "graph_features": {
                "graph_date": graph_date_str,
                "graph_penalty": round(float(alert.get("graph_penalty", 0.0)), 6),
                "is_high_risk_seed": bool(alert.get("is_high_risk_seed", False)),
                "received_from_high_risk": bool(alert.get("received_from_high_risk", False)),
                "investigation_flag": bool(alert.get("investigation_flag", False)),
            },
            "transactions": transactions,
        }

        try:
            generated_text = _format_batch_sar_summary(structured_case)  #update
        except Exception as e:
            print(f"SAR generation failed for {account}: {e}")
            generated_text = f"SYSTEM ERROR: Failed to generate SAR. {e}"

        sar_reports.append(generated_text)

    print(f"Generated {len(sar_reports)} account/day SAR drafts.")
    return {"sar_reports": sar_reports, "final_insights": top_alerts}


# ---------------------------------------------------------------
# 9. Evaluation Node (Offline Labels + Live Daily Health Telemetry)
# ---------------------------------------------------------------
def _threshold_sweep(model_name: str, scores, y_true, thresholds=None):
    scores = np.asarray(scores, dtype=np.float32)
    y_true = np.asarray(y_true).astype(int)

    if len(scores) != len(y_true):
        print(f"Sweep skipped for {model_name}: {len(scores)} scores vs {len(y_true)} labels")
        return

    if thresholds is None:
        thresholds = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.75]

    base_rate = y_true.mean()
    print(f"\n--- Threshold sweep: {model_name} | base rate={base_rate:.4%} ---")
    for t in thresholds:
        pred = scores >= t
        p, r, f, _ = precision_recall_fscore_support(
            y_true, pred, average="binary", zero_division=0
        )
        lift = (p / base_rate) if base_rate > 0 else 0.0
        print(
            f"thr={t:.2f} | flagged={int(pred.sum()):>8} | "
            f"precision={p:.4f} | recall={r:.4f} | f1={f:.4f} | lift={lift:5.1f}x"
        )


def _print_metrics(model_name: str, y_true: np.ndarray, y_pred: np.ndarray):
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    print(f"\n--- {model_name} ---")
    print(f"  Precision : {precision:.4f}")
    print(f"  Recall    : {recall:.4f}")
    print(f"  F1-Score  : {f1:.4f}")
    print("  Confusion Matrix:")
    print(f"    [[TN: {cm[0,0]}  FP: {cm[0,1]}]]")
    print(f"    [[FN: {cm[1,0]}  TP: {cm[1,1]}]]")


def evaluation_node(state: dict) -> dict:
    val_df = state["final_df"]
    account_results = state.get("risk_scores", state["subgraph_data"]["account_results"])

    #update: always emit live daily health telemetry even when ground-truth labels are absent
    scores = pd.to_numeric(account_results["final_risk_score"], errors="coerce").fillna(0.0)
    flags = account_results["investigation_flag"].fillna(False).astype(bool)
    live_telemetry = {
        "account_days_scored": int(len(account_results)),
        "account_days_flagged": int(flags.sum()),
        "alert_rate": float(flags.mean()) if len(account_results) else 0.0,
        "score_p50": float(np.quantile(scores, 0.50)) if len(scores) else 0.0,
        "score_p95": float(np.quantile(scores, 0.95)) if len(scores) else 0.0,
        "score_p99": float(np.quantile(scores, 0.99)) if len(scores) else 0.0,
    }
    print(
        f"­ƒôê Live Telemetry | scored={live_telemetry['account_days_scored']:,} | "
        f"flagged={live_telemetry['account_days_flagged']:,} ({live_telemetry['alert_rate']:.2%}) | "
        f"p50={live_telemetry['score_p50']:.4f} | p99={live_telemetry['score_p99']:.4f}"
    )

    true_label_col = "Is Laundering"
    if true_label_col not in val_df.columns:
        print(f"Ôä╣´©Å Ground truth column '{true_label_col}' not found. Skipping supervised metrics.")
        return {"evaluation_metrics": {"live_telemetry": live_telemetry}}  #update

    print("--- STARTING PIPELINE EVALUATION ---")

    y_true_trans = val_df[true_label_col].astype(int).to_numpy()
    ml_probs = state.get("ml_probabilities", {})

    xgb_preds = np.array(ml_probs.get("xgb_prob", [])) >= 0.50
    ae_preds = np.array(ml_probs.get("anomaly_score", [])) >= 0.98
    beh_preds = np.array(ml_probs.get("behavioral_score", [])) >= 0.40

    print("\n================ INDIVIDUAL MODEL PERFORMANCE (Transaction Grain) ================")
    _print_metrics("XGBoost Model", y_true_trans, xgb_preds)
    _print_metrics("Autoencoder Anomaly Model", y_true_trans, ae_preds)
    _print_metrics("Behavioral Risk Model", y_true_trans, beh_preds)

    _threshold_sweep("Behavioral Risk Model", ml_probs.get("behavioral_score", []), y_true_trans)
    _threshold_sweep("XGBoost Model", ml_probs.get("xgb_prob", []), y_true_trans)
    _threshold_sweep("Autoencoder Anomaly Model", ml_probs.get("anomaly_score", []), y_true_trans,
                     thresholds=[0.50, 0.70, 0.80, 0.90, 0.92, 0.95, 0.98])

    print("\n================ FINAL RISK AGENT PERFORMANCE (Account/Day Grain) ================")

    date_col = "Transaction_Date" if "Transaction_Date" in val_df.columns else "Timestamp"
    val_df["_graph_date"] = pd.to_datetime(val_df[date_col], errors="coerce").dt.normalize()

    #update: evaluate across both sender and receiver accounts on laundering transactions
    truth_frames = [
        val_df[["_graph_date", "Account", true_label_col]],
    ]
    if "Account_duplicated_0" in val_df.columns:
        truth_frames.append(
            val_df[["_graph_date", "Account_duplicated_0", true_label_col]].rename(
                columns={"Account_duplicated_0": "Account"}
            )
        )
    account_day_truth = (
        pd.concat(truth_frames, ignore_index=True)
        .groupby(["_graph_date", "Account"], as_index=False)[true_label_col]
        .max()
        .rename(columns={true_label_col: "is_laundering_day"})
    )

    available_cols = [c for c in ["graph_date", "Account", "final_risk_score", "investigation_flag"] if c in account_results.columns]
    evaluated_days = account_day_truth.merge(
        account_results[available_cols],
        left_on=["_graph_date", "Account"],
        right_on=["graph_date", "Account"],
        how="left"
    )

    evaluated_days["investigation_flag"] = evaluated_days["investigation_flag"].fillna(False).astype(bool)

    try:
        evaluated_days.to_parquet(config.REPO_ROOT / "eval_days.parquet")
    except Exception as e:
        print(f"ÔÜá´©Å Could not save eval_days.parquet: {e}")

    y_true_days = evaluated_days["is_laundering_day"].astype(int).to_numpy()
    y_pred_days = evaluated_days["investigation_flag"].to_numpy()

    _print_metrics("Risk Agent (Account/Day Alerts)", y_true_days, y_pred_days)

    total_days = len(evaluated_days)
    flagged_days = int(y_pred_days.sum())
    tp_days = int((y_true_days & y_pred_days).sum())

    print(f"\n­ƒôè Summary: Flagged {flagged_days} out of {total_days} Account/Days.")
    print(f"   True Positive Days: {tp_days}")
    if flagged_days > 0:
        print(f"   Ô£à Real Account/Day Precision: {tp_days / flagged_days:.4f} ({(tp_days / flagged_days)*100:.1f}%)")

    def to_native(metrics):
        return tuple(float(x) if x is not None else None for x in metrics)

    return {
        "evaluation_metrics": {
            "live_telemetry": live_telemetry,  #update
            "xgboost": to_native(precision_recall_fscore_support(y_true_trans, xgb_preds, average='binary', zero_division=0)),
            "autoencoder": to_native(precision_recall_fscore_support(y_true_trans, ae_preds, average='binary', zero_division=0)),
            "behavioral": to_native(precision_recall_fscore_support(y_true_trans, beh_preds, average='binary', zero_division=0)),
            "risk_agent_account_day": to_native(precision_recall_fscore_support(y_true_days, y_pred_days, average='binary', zero_division=0))
        }
    }


# ---------------------------------------------------------------
# 10. Customer Deviation Node
# ---------------------------------------------------------------
def customer_deviation_node(state: dict) -> dict:
    """Add customer-deviation features to final_df BEFORE models run."""
    print("--- ADDING CUSTOMER DEVIATION FEATURES ---")
    df = state["final_df"].copy()
    df = add_customer_deviation_features(df)
    return {"final_df": df}
