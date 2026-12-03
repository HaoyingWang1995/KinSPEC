# KinSPEC

KinSPEC is a machine-learning workflow for compound–kinase interaction prediction and kinase-selectivity analysis. It combines molecular features from a Linear Sparse Autoencoder (LSAE), kinase binding-pocket features derived from KLIFS-aligned sequences, and an XGBoost classifier. The repository contains training and evaluation notebooks, feature-embedding resources, interpretation scripts, baseline wrappers, and supplementary analyses. Large processed datasets and predictive model archives are distributed separately.

## Feature pipeline

1. Generate radius-2, 4,096-bit Morgan fingerprints for compounds.
2. Encode them using the pretrained LSAE and retain **417** molecular features.
3. Encode **85 KLIFS pocket positions × 23 residue-property indicators = 1,955** kinase features.
4. Reduce the kinase block to **200** dimensions with Multiple Correspondence Analysis (MCA).
5. Concatenate features in **molecular, then kinase** order and train or load XGBoost: **417 + 200 = 617 inputs**.
6. Evaluate on VSDS, KIBA, and Karaman; interpret predictions with SHAP, pocket-property mapping, and entropy analysis.

Prepared features and model weights allow evaluation without retraining the autoencoder, refitting MCA, or retraining XGBoost. KinSPEC_LTS uses the same main representation with a Karaman-similarity-filtered training pool.

## Repository structure

```text
KinSPEC/
├── LICENSE
├── README.md
├── environment.yml
├── kinspec_paths.py                    # Shared project-root paths and filename aliases
├── data_split/                         # Five dataset-construction notebooks
├── dataset/
│   └── download_dataset_hf.py          # Download helper; large data are separate
├── model/
│   └── download_model_hf.py            # Download and extract model archives
├── feature_embedding/
│   ├── mol/                           # LSAE notebooks, weights, indices, decoder
│   └── Kinase_test_MCA/                # PSM/MCA notebooks and released feature tables
├── model_training/                    # Training and evaluation notebooks
├── model_interpretability/            # SHAP, KernelSHAP, background and entropy scripts
└── others/
    ├── baseline/                      # HitScreen, MolTrans, PSICHIC, TransformerCPI wrappers
    ├── Morgan_ablation/               # Morgan training and supplementary analyses
    ├── one_hot_embedding_test/         # Amino-acid one-hot and MCA resources
    ├── pure_PSM_workflow/              # Six analysis entry points, validation, tests
    ├── karaman_selectivity/            # Revised Karaman analyses (Figure 5, Data S15, Tables S17 and S20)
    ├── Prior_conflict_pair_analysis/   # Archived prior-conflict analyses
    ├── M6_PSM_feature_sharing/         # Feature-sharing analysis results
    ├── draw_figures/                   # VSDS, KIBA LUDe and Karaman plotting
    ├── screening_controls/             # Nearest-neighbour ranking, decoy probe, ligand-only ablation and band overlap
    ├── kinase_baselines/               # Kinase-domain PSICHIC and matched MMCLKin comparisons
    ├── molecular_representations/      # Fingerprint reconstruction and screening with alternative ligand encoders
    ├── lsae_sensitivity/               # Sensitivity to the three LSAE regularisation weights
    ├── attribution_validation/         # Ligand feature recovery, residue contacts and pocket conservation
    └── M6_PSM_feature_sharing/         # PSM feature-sharing results
```

Downloaded data belong in `dataset/`; extracted predictive weights belong in subfolders of `model/`. Interpretation and evaluation workflows create their output directories when run. `kinspec_paths.py` resolves project-relative paths for the scripts and notebooks.

## Installation

Clone the code and create the supplied environment:

```bash
git clone https://github.com/HaoyingWang1995/KinSPEC.git
cd KinSPEC
conda env create -f environment.yml
conda activate KinSPEC
python -m pip install huggingface_hub jupyterlab prince seaborn statsmodels openpyxl
jupyter lab
```

`environment.yml` specifies Python 3.11 and the main numerical, PyTorch, XGBoost, RDKit, Optuna, and SHAP dependencies. Its platform/CUDA-specific package pins may require adjustment for a different machine. The additional command installs the downloader, notebook, MCA, and plotting dependencies.

Training notebooks commonly configure CUDA. Review their configuration cells before using a CPU machine. Baselines also require their upstream packages and preprocessing resources.

## Download datasets and predictive weights

Download the processed data from the [Hugging Face dataset repository](https://huggingface.co/datasets/Lumineb/KinSPEC) and predictive weights from the [Hugging Face model repository](https://huggingface.co/Lumineb/KinSPEC). The repository includes separate download helpers for each. Reviewers can access both repositories using the token provided in the rebuttal. Run `hf auth login` and enter that token when prompted before using the download helpers.

```bash
# For reviewers: enter the token provided in the rebuttal when prompted.
hf auth login

# Inspect accessible files before selecting downloads.
python dataset/download_dataset_hf.py --list
python model/download_model_hf.py --list

# Minimal prepared Karaman/LTS inputs, provided they appear in the file lists.
python dataset/download_dataset_hf.py --files \
    Karaman_Kinase_selectivity_filtered_withseq.csv \
    Karaman_10_50_filtered_SAE_latent_top95_features_from_merge_v4.csv
python model/download_model_hf.py --files KinSPEC.tar.gz
```

The default download destinations are the scripts' own `dataset/` and `model/` directories. Model `.tar.gz` files are extracted automatically; the dataset helper automatically extracts `data_split_from_merged_true_fold.tar.gz`. Both helpers support `--files`, `--include`, `--out`, `--no-extract`, and `--remove-archives`. Running either without file-selection options downloads all accessible release files and can require substantial disk space.

Expected model groups after obtaining the corresponding resources:

| Folder | Representation or purpose |
|---|---|
| `model/KinSPEC/` | Main 417 LSAE + 200 MCA models; full pool, six bands, and LTS |
| `model/KinSPEC_default/` | Default-parameter main band models |
| `model/PSM_raw/` | 417 LSAE + 1,955 raw PSM = 2,372 inputs |
| `model/onehot_MCA/` | 417 LSAE + 200 amino-acid one-hot/MCA = 617 inputs |
| `model/onehot_raw/` | 417 LSAE + 1,700 amino-acid one-hot = 2,117 inputs |
| `model/Morgan_raw/` | 4,096 raw Morgan + 200 MCA = 4,296 inputs |
| `model/{HitScreen,MolTrans,PSICHIC,TransformerCPI}/` | Retrained baseline weights |

Use weights matching the selected feature representation. Check the model repository's file list for available archives; obtain the corresponding ablation weights or train them with the appropriate workflow.

## Dataset conventions

Similarity bands are `10_50`, `20_60`, `30_70`, `40_80`, `50_90`, and `60_100`, with five train/validation folds per band. Typical band files are:

```text
dataset/train_band_<range>_with_smiles_protein_seq.csv
dataset/train_band_<range>_LSAE_latent_top95_features_v4.csv
dataset/train_band_<range>_morgan_one_hot.csv
dataset/data_split_from_merged_true_fold/
  band_0.10_0.50/train_valid_split/train_valid_1/{train.csv,valid.csv}
```

Morgan matrix CSVs are **headerless** (`header=None`); released LSAE latent CSVs have a header and **417 columns**. Keep each feature matrix aligned with its source table's row order. Apply any filtering, sorting, or shuffling to both. Read binary-string `Morgan` columns as strings to retain leading zeros.

Flat training tables use names such as `SMILES`, `Protein_Sequence`, and `unified_bio_label`; fold tables use `Ligand`, `Protein`, and `classification_label`. LUDe-augmented KIBA workflows use `KIBA_seen_LUDe_augment_sim08.csv` and `KIBA_unseen_LUDe_augment_sim08.csv`; the unseen LSAE filename retains `augmented`: `KIBA_unseen_LUDe_augmented_sim08_LSAE_latent_top95_features_v4.csv`.

## Training and evaluation

Start Jupyter from the repository root and execute each notebook's first path-setup cell before the remaining cells.

| Notebook in `model_training/` | Purpose |
|---|---|
| `KinSPEC_full_data_training_MCA_v4.ipynb` | Tune/train the full-pool model and evaluate on VSDS |
| `load_KinSPEC_similarity_band_training_MCA_v4.ipynb` | Train five-fold similarity-band models using hyperparameters selected on the full training pool. |
| `KinSPEC_similarity_band_training_MCA_default_param_v4.ipynb` | Train/evaluate default-parameter band models |
| `KinSPEC_LTS_Karaman_sim05_training_MCA_v4.ipynb` | Train the main LTS model |
| `KinSPEC_LTS_Karaman_sim05_training_MCA_v4_onehot.ipynb` | Train the LTS one-hot/MCA variant |
| `KinSPEC_LTS_Karaman_sim05_training_MCA_v4_pure_PSM.ipynb` | Train, save, and evaluate the LTS raw PSM model |
| `load_KinSPEC_MCA_KIBA_v4.ipynb` | Evaluate band models on non-augmented KIBA seen targets |
| `load_KinSPEC_MCA_KIBA_seen_LUDe_augment_v4.ipynb` | Evaluate band models on LUDe-augmented KIBA seen targets |
| `load_model_KinSPEC_karaman_selectivity_test_MCA_v4.ipynb` | Evaluate band fold models on Karaman |
| `load_model_KinSPEC_karaman_selectivity_test_MCA_ready_to_use_v4.ipynb` | Evaluate the supplied KinSPEC_LTS model on Karaman |

`KinSPEC_similarity_band_training_MCA_v4.ipynb` contains only a path-setup cell; use the band-training notebook listed above. Set `band_range` (e.g. `0.10_0.50`) and `band_range_2` (`10_50`) consistently when training band models.

To reproduce the revised Karaman results for Figure 5, Supplementary Data S15 and Tables S17 and S20, run [`bash others/karaman_selectivity/reproduce.sh`](others/karaman_selectivity/reproduce.sh) from the repository root. The analysis uses all 38 compounds and defines activity as Kd < 1,000 nM. The cached summaries, figures and logs in [the archived prior-conflict analysis](others/Prior_conflict_pair_analysis/) predate the Karaman label correction.

The two Karaman evaluation notebooks run checkpoint inference when all required inputs are available and otherwise use the released pair scores. Set `KARAMAN_SCORE_SOURCE=checkpoints` or `KARAMAN_SCORE_SOURCE=released` to select the source explicitly. For checkpoint inference with [the LTS notebook](model_training/load_model_KinSPEC_karaman_selectivity_test_MCA_ready_to_use_v4.ipynb), use these inputs:

```text
dataset/Karaman_Kinase_selectivity_filtered_withseq.csv
dataset/Karaman_10_50_filtered_SAE_latent_top95_features_from_merge_v4.csv
feature_embedding/Kinase_test_MCA/human_482_typical_kinase_1955bit.csv
feature_embedding/Kinase_test_MCA/MCA_klifs_482_200D_features.csv
model/KinSPEC/KinSPEC_LTS_Karaman_sim05_training_pool_MCA_200D_v4.json
```

The notebook writes selectivity outputs under `evaluation_result/Karaman_MAC_result_LTS_v4/`. Main full-pool weights are named `KinSPEC_full_training_pool_MCA_200D_v4.json`; band weights use `KinSPEC_MCA_training_band_<range>_fold<1-5>_model_v4.json`.

## Feature generation and dataset construction

[Molecular notebooks](feature_embedding/mol/) train the LSAE and extract embeddings for the full pool, similarity bands, VSDS, KIBA, Karaman, and LTS. Supplied `.pt` resources include the LSAE, ranked latent-feature indices, and the LTS decoder. Use the first **417** ranked features for the KinSPEC model.

[protein_to_binary_MCA.ipynb](feature_embedding/Kinase_test_MCA/protein_to_binary_MCA.ipynb) encodes the pocket features; [MCA_klifs.ipynb](feature_embedding/Kinase_test_MCA/MCA_klifs.ipynb) fits MCA and exports coordinates, contributions, inertia, and stability resources. The released MCA table covers **482 human kinases**.

[data_split/](data_split/) contains five notebooks for constructing the training pool, similarity subsets, KIBA benchmarks, and Karaman benchmark. Review their source-data requirements and input paths before running them. Evaluation with prepared data does not require rerunning dataset construction.

## Model interpretation

The main workflow is [KinSPEC_interpretability_v9.py](model_interpretability/KinSPEC_interpretability_v9.py). Before running it, place the molecular and kinase background files in `model_interpretability/background_data/` with the following structure:

```text
model_interpretability/
└── background_data/
    ├── training_unique_morgan_fingerprints.csv
    └── training_unique_kinases_1955bit_MCA200.csv
```

Once the models and background inputs are available:

```bash
python model_interpretability/KinSPEC_interpretability_v9.py \
    --output-root model_interpretability/encoder_topk_v9_new_run

python model_interpretability/KinSPEC_kernelshap_rf.py \
    --pair Imatinib_ABL1 \
    --outdir model_interpretability/kernelshap_Imatinib_ABL1_new_run
```

`KinSPEC_kernelshap_rf.py` imports both `KinSPEC_interpretability_v9.py` and `KinSPEC_kernelshap_control.py`; keep all three files. `KinSPEC_kernelshap_control.py` need not be executed first. `KinSPEC_kernelshap_rf.py` uses SAE + XGBoost. [compare_v9_kernelshap_atoms_rf.py](model_interpretability/compare_v9_kernelshap_atoms_rf.py) compares existing outputs rather than generating the underlying SHAP runs. Additional entropy and residue summaries are implemented in the other scripts and [entropy_analysis.ipynb](model_interpretability/entropy_analysis.ipynb).

## Supplementary analyses

### Raw PSM analyses

[others/pure_PSM_workflow/](others/pure_PSM_workflow/) compares the raw kinase property encoding with MCA using performance, attribution, selectivity, and control analyses. It provides six entry points:

| Entry point | Purpose |
|---|---|
| `run_performance.py` | VSDS/Karaman performance and score decomposition |
| `run_attribution.py` | Per-kinase SHAP, individuality, overlap, and redundant attribution |
| `run_controls.py` | Encoding, deduplication, crossed hyperparameters, and dimension controls |
| `run_selectivity.py` | Similarity dependence, adversarial subsets, and stratification |
| `run_history.py` | Historical importance, stability, and exploratory analyses |
| `run_tables.py` | Export fixed historical SI values, rather than newly computed summaries |

Default inputs are **22 CSVs directly in `dataset/` plus 31 MCA and 31 PSM JSON models** in `model/KinSPEC/` and `model/PSM_raw/`. [release_input_manifest.csv](others/pure_PSM_workflow/release_input_manifest.csv) lists the expected paths and sizes. After downloading the datasets and extracting the matching model archives, copy the seven PSM/MCA feature tables from `feature_embedding/Kinase_test_MCA/` and the two Karaman result CSVs from `others/pure_PSM_workflow/` into their expected `dataset/` locations with `--copy-existing`.

`prepare_release_inputs.py` without arguments only checks files. `--copy-existing` copies available source files to missing destinations, retains the source files, and does not overwrite existing destinations. It does not download files. Prepare and check the inputs before starting an analysis:

```bash
cd others/pure_PSM_workflow

# Copy the nine supplementary CSVs into dataset/ and check all 84 inputs.
python prepare_release_inputs.py --copy-existing

# Check paths and sizes without copying files.
python prepare_release_inputs.py

# Inspect the analysis and its required inputs, then run selected workflows.
python run_attribution.py --dry-run
python run_attribution.py --check
python run_performance.py --device cpu
python run_selectivity.py --steps guilt,strat --device cpu
```

`--dry-run` lists the work; `--check` checks input availability. New results default to this directory's `results/`. Controls include retraining, and SHAP attribution may require substantial time and memory.

### Baselines and other analyses

[others/baseline/](others/baseline/) contains KinSPEC-specific wrappers for HitScreen, MolTrans, PSICHIC, and TransformerCPI. Obtain their upstream implementations and prepare the expected embeddings before running the wrappers. The scripts expect upstream code under `external/<baseline>/`, MolTrans ESPF resources under `external/MolTrans/ESPF/`, prepared inputs under `dataset/preprocessed/<baseline>/`, and checkpoints under `model/<baseline>/`.

The [screening controls](others/screening_controls/) cover nearest-neighbour ranking, active–decoy separability, ligand-only screening and overlap between training bands. The [kinase baseline comparisons](others/kinase_baselines/) evaluate kinase-domain PSICHIC and MMCLKin. Molecular analyses compare [raw Morgan fingerprints with LSAE features](others/Morgan_ablation/), assess [fingerprint reconstruction and screening with alternative representations](others/molecular_representations/), and test [sensitivity to LSAE regularisation](others/lsae_sensitivity/). The [attribution analyses](others/attribution_validation/) compare highly ranked ligand environments with literature-defined features and examine ligand contacts and residue conservation at highly ranked kinase positions. The [Karaman analysis](others/karaman_selectivity/) provides the final selectivity and training-prior results for all 38 compounds.

## License and citation

KinSPEC code is released under the [Apache License 2.0](LICENSE). Third-party datasets and baseline implementations retain their respective licenses and terms. Cite the KinSPEC publication when its bibliographic details are available, along with the original resources used in your analysis.
