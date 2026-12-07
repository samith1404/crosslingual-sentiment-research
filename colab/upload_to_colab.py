#!/usr/bin/env python3
"""Copy the raw dataset files needed by the three Google Colab notebooks
(11, 13, and 15) into a staging folder ready for Google Drive.

Creates under <destination>:
  <destination>/data/raw/sentimix_official/
  <destination>/data/raw/dravidian/DravidianCodeMix/
  <destination>/results/transformers/
  <destination>/results/shap/

Usage:
  python3 artefact/colab/upload_to_colab.py [destination_path]

Defaults to the COLAB_DRIVE_DIR environment variable or './colab_upload'.
"""

import os
import sys
import shutil

DEFAULT_DEST_DIR = os.environ.get("COLAB_DRIVE_DIR", "colab_upload")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ARTEFACT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
SOURCE_SENTIMIX_DIR = os.path.join(ARTEFACT_ROOT, "data", "raw", "sentimix_official")
SOURCE_DRAVIDIAN_DIR = os.path.join(ARTEFACT_ROOT, "data", "raw", "dravidian", "DravidianCodeMix")

SENTIMIX_FILES = [
    "Hinglish_train_14k_split_conll.txt",
    "Hinglish_dev_3k_split_conll.txt",
    "Hinglish_test_unalbelled_conll_updated.txt",
    "Hinglish_test_labels.txt",
]

DRAVIDIAN_FILES = [
    "tamil_sentiment_full_train.csv",
    "tamil_sentiment_full_dev.csv",
    "tamil_sentiment_full_test.csv",
    "mal_full_sentiment_train.csv",
    "mal_full_sentiment_dev.csv",
    "mal_full_sentiment_test.csv",
]


def stage_files(source_dir, target_dir, filenames):
    """Copy a list of dataset files from source_dir into target_dir."""
    copied = 0
    total_bytes = 0
    for fname in filenames:
        src_file = os.path.join(source_dir, fname)
        dst_file = os.path.join(target_dir, fname)
        if not os.path.exists(src_file):
            print(f"  [ERROR] Source file not found: {src_file}", file=sys.stderr)
            continue
        shutil.copy2(src_file, dst_file)
        file_size = os.path.getsize(dst_file)
        copied += 1
        total_bytes += file_size
        print(f"  [COPIED] {fname:<45} ({file_size:>9,} bytes)")
    return copied, total_bytes


def main():
    dest_base = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DEST_DIR
    target_sentimix_dir = os.path.join(dest_base, "data", "raw", "sentimix_official")
    target_dravidian_dir = os.path.join(dest_base, "data", "raw", "dravidian", "DravidianCodeMix")
    target_trans_results = os.path.join(dest_base, "results", "transformers")
    target_shap_results = os.path.join(dest_base, "results", "shap")

    print("Transferring Colab dataset files...")
    print(f"Artefact Root: {os.path.relpath(ARTEFACT_ROOT, os.getcwd())}")
    print(f"Destination:   {dest_base}")
    print("-" * 60)

    for directory in (
        target_sentimix_dir,
        target_dravidian_dir,
        target_trans_results,
        target_shap_results,
    ):
        os.makedirs(directory, exist_ok=True)

    print("Staging SentiMix dataset files:")
    c1, b1 = stage_files(SOURCE_SENTIMIX_DIR, target_sentimix_dir, SENTIMIX_FILES)

    print("\nStaging Dravidian dataset files (Tamil & Malayalam):")
    c2, b2 = stage_files(SOURCE_DRAVIDIAN_DIR, target_dravidian_dir, DRAVIDIAN_FILES)

    print("-" * 60)
    print(f"Successfully staged {c1 + c2} files ({b1 + b2:,} bytes).")
    print("Output directories prepared:")
    print(f"  - {target_trans_results}")
    print(f"  - {target_shap_results}")
    print("Ready for Google Drive mounting and Colab notebook execution.")


if __name__ == "__main__":
    main()
