#!/usr/bin/env python3
"""
Calculate dataset statistics for train, validation, and test splits.
Outputs total patients, number of nodules, and percentage of malignant nodules.
"""

import pandas as pd
import os


def calculate_stats(df, split_name):
    """Calculate statistics for a dataset split."""
    total_nodules = len(df)
    unique_patients = df['PatientID'].nunique()
    malignant_count = (df['label'] == 1).sum()
    malignant_pct = (malignant_count / total_nodules * 100) if total_nodules > 0 else 0

    print(f"\n{'='*60}")
    print(f"{split_name.upper()} SET")
    print(f"{'='*60}")
    print(f"Total Patients:       {unique_patients:,}")
    print(f"Total Nodules:        {total_nodules:,}")
    print(f"Malignant Nodules:    {malignant_count:,}")
    print(f"% Malignant:          {malignant_pct:.2f}%")

    return {
        'split': split_name,
        'patients': unique_patients,
        'nodules': total_nodules,
        'malignant': malignant_count,
        'malignant_pct': malignant_pct
    }


def main():
    # Define file paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    files = {
        'train': os.path.join(base_dir, 'train.csv'),
        'valid': os.path.join(base_dir, 'valid.csv'),
        'test': os.path.join(base_dir, 'test.csv')
    }

    results = []

    # Calculate stats for each split
    for split_name, file_path in files.items():
        if os.path.exists(file_path):
            df = pd.read_csv(file_path)
            stats = calculate_stats(df, split_name)
            results.append(stats)
        else:
            print(f"\nWARNING: {file_path} not found!")

    # Print summary table
    if results:
        print(f"\n{'='*60}")
        print("SUMMARY TABLE")
        print(f"{'='*60}")
        print(f"{'Split':<10} {'Patients':<12} {'Nodules':<12} {'Malignant':<12} {'% Malignant':<12}")
        print(f"{'-'*60}")
        for r in results:
            print(f"{r['split']:<10} {r['patients']:<12,} {r['nodules']:<12,} "
                  f"{r['malignant']:<12,} {r['malignant_pct']:<12.2f}")

        # Calculate totals across all splits
        total_patients = sum(r['patients'] for r in results)
        total_nodules = sum(r['nodules'] for r in results)
        total_malignant = sum(r['malignant'] for r in results)
        overall_malignant_pct = (total_malignant / total_nodules * 100) if total_nodules > 0 else 0

        print(f"{'-'*60}")
        print(f"{'TOTAL':<10} {total_patients:<12,} {total_nodules:<12,} "
              f"{total_malignant:<12,} {overall_malignant_pct:<12.2f}")
        print(f"{'='*60}")


if __name__ == '__main__':
    main()
