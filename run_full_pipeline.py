"""Compatibility entry point for the FINDETECT batch pipeline."""
from src.batch.runner import build_daily_parquet, main, run_batch, save_outputs, OUTPUT_ROOT


if __name__ == "__main__":
    main()
