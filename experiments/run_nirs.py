"""
Copyright (C) 2025, CEA

This program is free software; you can redistribute it and/or modify
it under the terms of the Creative Commons Attribution-NonCommercial-ShareAlike 4.0
International License.

Example usage:

export SILICONFLOW_API_KEY="sk-your-api-key-here"
python -m experiments.run_nirs --nirs siliconflow --dataset nb15 --nids ideal

or

python -m experiments.run_nirs --nirs siliconflow --dataset nb15 --nids ideal --api_key sk-your-api-key-here
"""

import os
import sys
import time

import numpy as np
import polars as pl

# Add parent directory to path
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)

from nirs.eval import eval_nirs
from nirs.datasets import load_dataset
from nirs import WindowNIRS, HeuristicNIRS, SiliconFlowNIRS
from nids.utils import apply_quantile_threshold


from nirs.parse_args import get_args, get_resfile_name


def eval_nirs_real(
        df: pl.DataFrame,
        nirs: WindowNIRS,
        nids_pred: pl.Series,
        fpr: float,
        update_time_ms: float,
        seed: int,
) -> pl.DataFrame:
    """
    Evaluate NIRS performance with real NIDS alerts.

    Steps:
    1. Merge NIDS predictions into dataset
    2. Calculate quantile threshold based on target FPR
    3. Apply threshold to generate is_alert labels
    4. Run NIRS evaluation loop
    """
    # build a single dataframe for everything
    df = df.with_columns(
        pl.Series(values=np.arange(len(df)), name="idx"),
        pl.Series(values=np.zeros(len(df)), name="is_blocked"),
        pl.Series(values=nids_pred, name="nids_pred"),
    )

    # Calculate threshold based on target FPR, convert NIDS scores to binary alerts
    df, threshold = apply_quantile_threshold(df, 1 - fpr)
    print(rf"Threshold at {fpr * 100}% FPR", threshold)

    df = df.drop("nids_pred")

    # Calculate actual FPR and TPR
    real_fpr = df.filter(pl.col("label") == 0)["is_alert"].mean()
    tpr = df.filter(pl.col("label") == 1)["is_alert"].mean()

    print(f"FPR: {real_fpr}")
    print(f"TPR: {tpr}")

    # Run NIRS evaluation
    res_df = eval_nirs(df, nirs, update_time_ms, seed)

    return res_df


def eval_nirs_ideal(
        df: pl.DataFrame,
        nirs: WindowNIRS,
        update_time_ms: float,
        seed: int,
) -> pl.DataFrame:
    """
    Evaluate NIRS performance with ideal NIDS (using ground truth labels).

    Used for upper bound analysis, assuming perfect NIDS detection.
    """
    # Use ground truth labels as alerts
    df = df.with_columns(
        pl.Series(values=np.arange(len(df)), name="idx"),
        pl.Series(values=np.zeros(len(df)), name="is_blocked"),
        pl.col("label").alias("is_alert"),
    )

    res_df = eval_nirs(df, nirs, update_time_ms, seed)

    return res_df


if __name__ == "__main__":
    args = get_args()

    seed = args.seed
    fpr = args.fpr

    max_alert_window_idle_ms = 60_000
    max_alert_window_len_ms = 600_000
    benign_traffic_window_len_ms = 600_000
    max_rules = 10
    update_time_ms = args.update_time_ms

    dataset_name = args.dataset
    nirs_name = args.nirs

    print("-" * 20)
    print(f"Dataset: {dataset_name}")
    print(f"NIDS: {args.nids}")
    print(f"NIRS: {nirs_name}")
    print(f"FPR: {fpr}")
    print(f"Update time: {update_time_ms}")
    print(f"Seed: {seed}")

    # NIRS Factory: create NIRS instance based on command line arguments
    match args.nirs:
        case "base":
            # Base NIRS, no response, only for debugging baseline
            print("Using BaseNIRS (no response)")
            NIRS_Factory = lambda: WindowNIRS(
                max_alert_window_idle_ms=max_alert_window_idle_ms,
                max_alert_window_len_ms=max_alert_window_len_ms,
                benign_traffic_window_len_ms=benign_traffic_window_len_ms,
                max_rules=max_rules,
            )

        case "heuristic":
            # Heuristic NIRS: automatically generate rules based on statistical thresholds
            print(f"Using HeuristicNIRS (eps={args.eps})")
            NIRS_Factory = lambda: HeuristicNIRS(
                max_alert_window_idle_ms=max_alert_window_idle_ms,
                max_alert_window_len_ms=max_alert_window_len_ms,
                benign_traffic_window_len_ms=benign_traffic_window_len_ms,
                max_rules=max_rules,
                frac_benign_tolerance=args.eps,
            )

        case "siliconflow":
            # SiliconFlow DeepSeek API driven NIRS
            print(f"Using SiliconFlowNIRS")
            print(f"  Model: {args.model}")
            print(f"  Examples per prompt: {args.k_prompt}")
            print(f"  API Base URL: {args.base_url}")

            # Verify API Key is set (already checked in parse_args.py, extra safety here)
            if not args.api_key:
                raise ValueError(
                    "SiliconFlow API Key is required. "
                    "Set via --api_key or SILICONFLOW_API_KEY environment variable."
                )

            NIRS_Factory = lambda: SiliconFlowNIRS(
                api_key=args.api_key,
                model=args.model,
                base_url=args.base_url,
                num_examples_prompt=args.k_prompt,
                max_alert_window_idle_ms=max_alert_window_idle_ms,
                max_alert_window_len_ms=max_alert_window_len_ms,
                benign_traffic_window_len_ms=benign_traffic_window_len_ms,
                max_rules=max_rules,
            )

        case _:
            raise NotImplementedError(f"Unknown NIRS type: {args.nirs}")

    # Execute evaluation
    tic = time.perf_counter()

    # Load dataset
    df = load_dataset(dataset_name)
    print(f"\nDataset loaded: {len(df)} flows")
    print(df.head())

    # Select evaluation mode based on NIDS type
    if args.nids == "ideal":
        # Ideal mode: use ground truth labels as perfect NIDS
        print("\nRunning in IDEAL mode (perfect NIDS)")
        nirs = NIRS_Factory()
        res_df = eval_nirs_ideal(df, nirs, update_time_ms, seed)
    else:
        # Real mode: load NIDS prediction results
        print(f"\nRunning with NIDS: {args.nids}")
        nids_pred_file = f"results/temp/nids/{args.nids}_{args.dataset}_seed{args.seed}_pred.csv"

        # Check if NIDS prediction file exists
        if not os.path.exists(nids_pred_file):
            raise FileNotFoundError(
                f"NIDS prediction file not found: {nids_pred_file}\n"
                f"Please run NIDS evaluation first: python -m experiments.run_nids --dataset {dataset_name} --nids {args.nids}"
            )

        nids_pred = pl.read_csv(nids_pred_file)["pred"]
        nirs = NIRS_Factory()
        res_df = eval_nirs_real(df, nirs, nids_pred, fpr, update_time_ms, seed)

    toc = time.perf_counter()
    print(f"\nEvaluation time: {toc - tic:.2f} seconds")

    # Save results
    outdir = "results/temp"
    if not os.path.exists(outdir):
        os.makedirs(outdir)

    outfile = get_resfile_name(
        args.nids,
        dataset_name,
        nirs_name,
        fpr,
        args.eps,
        args.k_prompt,
        seed,
        update_time_ms
    )
    outfile = os.path.join(outdir, outfile)

    res_df.write_csv(outfile)
    print(f"Results saved to: {outfile}")

    # Calculate and output final metrics
    res_df = res_df.with_columns(
        df["label"],
        pl.col("is_blocked"),
    )

    # CBR: Correct Block Rate - proportion of correctly blocked attack traffic
    cbr = res_df.filter(pl.col("label") == 1)["is_blocked"].mean()
    # WBR: Wrong Block Rate - proportion of incorrectly blocked benign traffic
    wbr = res_df.filter(pl.col("label") == 0)["is_blocked"].mean()

    print("\n" + "=" * 40)
    print("FINAL RESULTS")
    print("=" * 40)
    print(f"CBR (Correct Block Rate): {cbr:.4f}")
    print(f"WBR (Wrong Block Rate):   {wbr:.4f}")
    print("=" * 40)