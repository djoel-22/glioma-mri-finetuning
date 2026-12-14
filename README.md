# Glioma MRI fine-tuning

Code for the reference pipeline, five continuation seeds, and BraTS-Africa external testing. Use Python 3.10 on Windows with CUDA.

```powershell
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python BraTS_Run2_MultiSeed_Pipeline/Run2_Code/prepare_dataset.py
python archive/Run1_20261203/source_snapshot/main.py
```

Place authorized BraTS 2023 and 2024 train/val releases under `dataset/BraTS2023` and `dataset/BraTS2024`. Copy the trained `model/finetune` checkpoint pair to `archive/Run1_20261203/model/finetune`. Place the official BraTS-Africa 2023 training archive (v2) under `external_data/BraTS_Africa`.

```powershell
python BraTS_Run2_MultiSeed_Pipeline/run_five_seeds.py
python experiments/Run3_External_Comparison/stage_cohort.py
python experiments/Run3_External_Comparison/run_external.py
```

Data and checkpoints are obtained or generated separately.
`paired_scores.py [--external] reference.csv seed1.csv ...` computes the paired bootstrap intervals from the per-case CSVs.
