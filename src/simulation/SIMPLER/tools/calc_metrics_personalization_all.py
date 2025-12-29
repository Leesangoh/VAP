"""
Wrapper script to calculate personalization metrics for all checkpoints in a directory
"""
import argparse
import subprocess
from pathlib import Path
import pandas as pd
import sys

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir",
        type=str,
        default="./results/results_zepa",
        help="Directory containing checkpoint subdirectories"
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default="./results/results_zepa/aggregated_results.csv",
        help="Output CSV file for aggregated results"
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)

    if not results_dir.exists():
        print(f"Error: Directory {results_dir} does not exist")
        sys.exit(1)

    # Find all checkpoint subdirectories
    checkpoint_dirs = [d for d in results_dir.iterdir() if d.is_dir()]

    if not checkpoint_dirs:
        print(f"Error: No checkpoint subdirectories found in {results_dir}")
        sys.exit(1)

    print(f"Found {len(checkpoint_dirs)} checkpoint directories:")
    for d in checkpoint_dirs:
        print(f"  - {d.name}")
    print()

    # Process each checkpoint
    all_results = []
    for ckpt_dir in checkpoint_dirs:
        print("=" * 80)
        print(f"Processing: {ckpt_dir.name}")
        print("=" * 80)

        # Run the metrics calculation script
        cmd = [
            sys.executable,
            "tools/calc_metrics_personalization.py",
            "--log-dir-root",
            str(ckpt_dir)
        ]

        try:
            result = subprocess.run(cmd, check=True, capture_output=False, text=True)

            # Read the generated CSV
            csv_path = ckpt_dir / "results.csv"
            if csv_path.exists():
                df = pd.read_csv(csv_path)
                all_results.append(df)
                print(f"✓ Successfully processed {ckpt_dir.name}")
            else:
                print(f"✗ Warning: No results.csv generated for {ckpt_dir.name}")
        except subprocess.CalledProcessError as e:
            print(f"✗ Error processing {ckpt_dir.name}: {e}")
            continue

        print()

    # Combine all results
    if all_results:
        combined_df = pd.concat(all_results, ignore_index=True)

        # Save aggregated results
        output_path = Path(args.output_csv)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        combined_df.to_csv(output_path, index=False, float_format="%.3f")

        print("=" * 80)
        print("AGGREGATED RESULTS")
        print("=" * 80)
        print(combined_df)
        print()
        print(f"Aggregated results saved to: {output_path}")
    else:
        print("No results were successfully processed")
        sys.exit(1)

if __name__ == "__main__":
    main()
