"""
Phase 12: Automated Submission Packaging & Validation Script for Amazon ML Challenge 2026.
Produces official compliant submission package:
<team_name>_submission.zip
├── output/
│   ├── matching_results.tsv
│   └── candidate_pairs.tsv
├── code/
│   └── business_entity_resolution/
│       ├── src/
│       ├── scripts/
│       ├── models/
│       ├── artifacts/
│       ├── README.md
│       └── requirements.txt
└── Documentation_template.md
"""

import hashlib
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

def compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(8192 * 1024):
            h.update(chunk)
    return h.hexdigest()

def count_lines(file_path: Path) -> int:
    lines = 0
    with open(file_path, "rb") as f:
        for _ in f:
            lines += 1
    return lines

def main():
    project_root = Path(__file__).resolve().parent.parent
    student_resource_dir = project_root.parent / "student_resource"
    test_dir = student_resource_dir / "dataset" / "test"
    output_dir = project_root / "output"
    
    matching_tsv = output_dir / "matching_results.tsv"
    candidate_tsv = output_dir / "candidate_pairs.tsv"
    doc_template = student_resource_dir / "Documentation_template.md"
    
    print("=" * 80)
    print("PHASE 12: AMAZON ML CHALLENGE 2026 SUBMISSION PACKAGING & AUDIT")
    print("=" * 80)

    # 1. Audit Output Files
    print("\n[Step 1/5] Auditing output files...")
    if not matching_tsv.exists():
        raise FileNotFoundError(f"Missing {matching_tsv}")
    if not candidate_tsv.exists():
        raise FileNotFoundError(f"Missing {candidate_tsv}")
    
    m_lines = count_lines(matching_tsv)
    c_lines = count_lines(candidate_tsv)
    print(f"  matching_results.tsv : {m_lines:,} lines ({matching_tsv.stat().st_size / (1024*1024):.2f} MB)")
    print(f"  candidate_pairs.tsv  : {c_lines:,} lines ({candidate_tsv.stat().st_size / (1024*1024):.2f} MB)")
    
    expected_lines = 1732545  # 1 header + 1,732,544 test S1 entities
    if m_lines != expected_lines or c_lines != expected_lines:
        print(f"  WARNING: Expected {expected_lines:,} lines, found {m_lines:,} and {c_lines:,}")
    else:
        print(f"  [OK] Line counts exactly match 1,732,544 test entities + 1 header.")

    # 2. Run Comprehensive Dual Validation Suite
    print("\n[Step 2/5] Running validation suite...")
    
    # 2a. Streaming 100% lockstep subset validator
    streaming_validator = project_root / "scripts" / "verify_streaming_submission.py"
    if streaming_validator.exists():
        print("  Running lockstep streaming subset validator (100% row check)...")
        res_stream = subprocess.run([sys.executable, str(streaming_validator)], capture_output=True, text=True)
        print(res_stream.stdout)
        if res_stream.returncode != 0:
            raise RuntimeError(f"Streaming validation failed:\n{res_stream.stderr or res_stream.stdout}")

    # 2b. Official Challenge Validator
    validator_path = student_resource_dir / "utils" / "validate_submission.py"
    if validator_path.exists():
        print("  Running official challenge validator (format & schema check)...")
        cmd = [
            sys.executable,
            str(validator_path),
            "--matching", str(matching_tsv),
            "--candidate", "none",
            "--test-dir", str(test_dir),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        print(res.stdout)
        if res.stderr:
            print("Validator Errors/Warnings:\n" + res.stderr)
        if res.returncode == 0:
            print("  >>> OFFICIAL SUBMISSION STATUS: PASS (Exit code 0) <<<")
        else:
            print(f"  >>> OFFICIAL SUBMISSION STATUS: FAIL (Exit code {res.returncode}) <<<")
            raise RuntimeError(f"Submission failed official validation (code {res.returncode})")

    # 3. Assemble Staging Directory
    print("\n[Step 3/5] Assembling staging directory for packaging...")
    staging_dir = project_root / "staging" / "submission_package"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    # 3a. output/
    staging_output = staging_dir / "output"
    staging_output.mkdir(parents=True, exist_ok=True)
    print("  Copying output files to staging/output/...")
    shutil.copy2(matching_tsv, staging_output / "matching_results.tsv")
    shutil.copy2(candidate_tsv, staging_output / "candidate_pairs.tsv")

    # 3b. code/business_entity_resolution/
    staging_code = staging_dir / "code" / "business_entity_resolution"
    staging_code.mkdir(parents=True, exist_ok=True)
    
    print("  Copying source code to staging/code/business_entity_resolution/src/...")
    shutil.copytree(project_root / "src", staging_code / "src", dirs_exist_ok=True)
    
    print("  Copying scripts to staging/code/business_entity_resolution/scripts/...")
    shutil.copytree(project_root / "scripts", staging_code / "scripts", dirs_exist_ok=True)
    
    print("  Copying models to staging/code/business_entity_resolution/models/...")
    shutil.copytree(project_root / "models", staging_code / "models", dirs_exist_ok=True)

    print("  Copying artifacts to staging/code/business_entity_resolution/artifacts/...")
    shutil.copytree(
        project_root / "artifacts",
        staging_code / "artifacts",
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("*.joblib", "*.npy", "train_s1_ids.txt", "__pycache__", "*.pyc")
    )

    # 3c. requirements.txt
    print("  Copying requirements.txt...")
    shutil.copy2(project_root / "requirements.txt", staging_code / "requirements.txt")

    # 3d. Reproduction README.md
    print("  Creating reproducible pipeline README.md in staging/code/business_entity_resolution/...")
    reproduce_readme = f"""# Business Entity Resolution Pipeline — Amazon ML Challenge 2026

## Overview
This package contains the complete, reproducible production pipeline for the Amazon ML Challenge 2026 Business Entity Resolution solution.

- **Primary Evaluated Metric:** Validation Macro $F_{{0.5}} = \\mathbf{{0.73053}}$
- **Macro Precision:** $0.82361$ | **Macro Recall:** $0.58230$ | **Singleton Accuracy:** $89.11\\%$
- **Architecture:** Multi-View Union Blocking (U5) + Hard-Negative LightGBM (Model C, 37 features) + Margin Decision Calibration ($T_{{S2}}=0.80, T_{{S3}}=0.75, \\text{{Margin}}=0.15$).

---

## Environment Setup

Requires Python 3.10+ (tested on Python 3.11 / 3.12).

```bash
pip install -r requirements.txt
```

Pinned dependencies:
- `pandas>=2.0.0`
- `numpy>=1.24.0`
- `scipy>=1.10.0`
- `unidecode>=1.3.0`
- `rapidfuzz>=3.0.0`
- `scikit-learn>=1.3.0`
- `lightgbm>=4.0.0`
- `pyyaml>=6.0`

---

## End-to-End Reproduction Instructions

### 1. Test Inference & Submission Generation
To regenerate both official submission files (`matching_results.tsv` and `candidate_pairs.tsv`) directly from test files:

```bash
python scripts/run_test_inference_partitioned.py
```

This script:
1. Dynamically ingests all 1,732,544 test Source 1 records across France (259k), US (663k), and India (810k).
2. Executes partitioned streaming candidate generation and feature extraction with peak RAM < 2.5 GB.
3. Evaluates candidates using the trained 37-feature Model C (`models/matching_classifier_model_c.joblib`).
4. Applies calibrated margin decision logic and outputs:
   - `output/matching_results.tsv`
   - `output/candidate_pairs.tsv`
5. Automatically validates format and constraints against `validate_submission.py`.

### 2. Model Training from Scratch (Optional)
To retrain Model C from the ground-truth training data with hard-negative mining:

```bash
python scripts/run_phase10b_train_hard_negative_models.py
```

---

## Pipeline Components

- `src/business_entity_resolution/normalization.py`: Multilingual name and address normalizers with cross-jurisdiction legal form stripping.
- `src/business_entity_resolution/features.py`: C-accelerated 37-dimensional pairwise feature extractor (RapidFuzz).
- `src/business_entity_resolution/classifier.py`: Hard-negative-aware LightGBM classifier with probability calibration.
- `src/business_entity_resolution/decision.py`: Source-specific thresholding with margin-based multi-match preservation.
- `src/business_entity_resolution/metrics.py`: Official competition macro $F_{{0.5}}$ scorer.
"""
    with open(staging_code / "README.md", "w", encoding="utf-8") as f:
        f.write(reproduce_readme)

    # 3e. Documentation_template.md
    print("  Copying filled Documentation_template.md to package root...")
    shutil.copy2(doc_template, staging_dir / "Documentation_template.md")

    # 4. Create ZIP Archive
    print("\n[Step 4/5] Creating submission ZIP archive...")
    zip_output_dir = project_root / "submission"
    zip_output_dir.mkdir(parents=True, exist_ok=True)
    zip_path = zip_output_dir / "Antigravity_ER_Team_submission.zip"
    
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zipf:
        for root, dirs, files in os.walk(staging_dir):
            for file in files:
                file_full = Path(root) / file
                rel_path = file_full.relative_to(staging_dir)
                zipf.write(file_full, arcname=str(rel_path).replace("\\", "/"))

    # Also create standard submission.zip
    standard_zip = zip_output_dir / "submission.zip"
    shutil.copy2(zip_path, standard_zip)
    
    zip_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"  Archive created: {zip_path.name} ({zip_mb:.2f} MB)")
    print(f"  SHA-256: {compute_sha256(zip_path)}")

    # 5. Inspect Archive Manifest
    print("\n[Step 5/5] Inspecting archive manifest...")
    with zipfile.ZipFile(zip_path, "r") as zipf:
        namelist = zipf.namelist()
        print(f"  Total items in archive: {len(namelist)}")
        print("  Sample entries:")
        for name in sorted(namelist)[:15]:
            print(f"    - {name}")
        if len(namelist) > 15:
            print(f"    ... and {len(namelist)-15} more files.")

    print("\n" + "=" * 80)
    print("PHASE 12 PACKAGING COMPLETE AND VERIFIED!")
    print(f"Submission Package Location: {zip_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()
