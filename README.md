# OuroDTA | Drug–Target Affinity Prediction with Pretrained Molecular and Protein Representations

<p align="center">
  <img src="assets/model_architecture.svg" alt="OuroDTA projects molecular and protein features into two 128-dimensional vectors and predicts affinity from their concatenation." width="960"/>
</p>

OuroDTA predicts the affinity of a small molecule for a protein from a SMILES string and an amino acid sequence. It combines two frozen encoders with a trainable regression network.

- **Ouroboros M1c** represents each molecule with 2,048 features.
- **ESM-2 t36 3B** represents each protein with 2,560 features.
- Two linear layers project these features to 128 dimensions each. A multilayer perceptron maps the concatenated vector to one affinity score.

The repository includes the complete **Davis** example, fixed partitions for **Davis, KIBA and BindingDB**, and per-sample predictions from **48 training runs**. The benchmark and encoder ablations share nine full-model runs.

## 🚀 Reproduce the Davis result on CPU

Run the following commands from the repository root. The example uses the stored features and all three Davis checkpoints. It runs offline once the packages are installed.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ourodta.reproduce
```

Use Python 3.8–3.11 with the pinned packages. The reference environment used Linux, Python 3.8.20 and PyTorch 2.2.0. To install a CPU-only PyTorch build on Linux, run `python -m pip install torch==2.2.0 --index-url https://download.pytorch.org/whl/cpu` before installing the requirements.

Expected output on the full Davis test partition

```text
davis.warm.ouro_esm 5010 rows MSE 0.1971 ± 0.0021 CI 0.8942 ± 0.0040
```

The output directory `outputs/inference/single/` contains predictions for every test row, `per_seed.csv` and `summary.csv`. Each metric is computed separately for seeds 42, 2026 and 4221. Tables report the mean and sample standard deviation across seeds on the same split.

## 📊 Reproduce the benchmark and encoder ablations

**Recompute the metrics from the original predictions** with the files in this repository.

```bash
python -m ourodta.reproduce --reference --suite all
```

This command reads [the original test predictions](reference/predictions.npz), recomputes each metric using the matching labels and checks all 48 runs against [the per-seed results](reference/metrics.csv). It writes the results to `outputs/reference/all/`.

**Run inference from every checkpoint** with the additional files in `ourodta-assets-v1.zip` (about 525 MiB). Download the file from **Releases**, save it next to the repository directory and extract it from the repository root. The archive creates `extra/` with 45 additional checkpoints, the KIBA and BindingDB feature tables, and the molecular graphs for all three datasets.

```bash
python -m zipfile -e ../ourodta-assets-v1.zip .
python -m ourodta.reproduce --suite all
```

Use `--suite benchmark` for the seven full-model evaluations or `--suite ablation` for the twelve encoder comparisons. To evaluate one configuration, specify its dataset, split and method.

```bash
python -m ourodta.reproduce --dataset kiba --split cold_target
python -m ourodta.reproduce --dataset bindingdb --method graph_esm
```

The original predictions give the values below. Fresh CPU inference can produce small numerical differences from the GPU runs. The `max_abs_delta` and `mean_abs_delta` columns in `per_seed.csv` compare each run with its original predictions.

### Affinity prediction

| Dataset   | Test set       |   Rows |           MSE ↓ |            CI ↑ |
| --------- | -------------- | -----: | ---------------: | ---------------: |
| Davis     | Released       |  5,010 | 0.1971 ± 0.0021 | 0.8942 ± 0.0040 |
| KIBA      | Released       | 19,653 | 0.1291 ± 0.0007 | 0.8974 ± 0.0006 |
| BindingDB | Released       | 10,743 | 0.4267 ± 0.0082 | 0.8786 ± 0.0028 |
| Davis     | Unseen drugs   |  6,194 | 0.6935 ± 0.0331 | 0.7016 ± 0.0243 |
| Davis     | Unseen targets |  5,919 | 0.3801 ± 0.0431 | 0.8557 ± 0.0005 |
| KIBA      | Unseen drugs   | 23,133 | 0.3672 ± 0.0072 | 0.8009 ± 0.0040 |
| KIBA      | Unseen targets | 24,017 | 0.3441 ± 0.0052 | 0.7422 ± 0.0047 |

### Encoder ablations on the released test sets

| Molecule  | Protein  | Method          |               Davis MSE ↓ |                KIBA MSE ↓ |           BindingDB MSE ↓ |
| --------- | -------- | --------------- | -------------------------: | -------------------------: | -------------------------: |
| GCN       | GatedCNN | `graph_gated` |           0.2588 ± 0.0123 |           0.1428 ± 0.0034 |           0.5083 ± 0.0153 |
| GCN       | ESM-2    | `graph_esm`   |           0.2461 ± 0.0064 |           0.1732 ± 0.0036 |           0.5298 ± 0.0052 |
| Ouroboros | GatedCNN | `ouro_gated`  |           0.2278 ± 0.0040 |           0.1308 ± 0.0009 |           0.4443 ± 0.0045 |
| Ouroboros | ESM-2    | `ouro_esm`    | **0.1971 ± 0.0021** | **0.1291 ± 0.0007** | **0.4267 ± 0.0082** |

The GCN and GatedCNN branches are trained from scratch. All four combinations use the same regression head, affinity loss and validation procedure within each dataset.

## Train with the paper settings

Train the Davis model on the three seeds and evaluate the resulting checkpoints. Use `--device cpu` to run on CPU. To check the workflow quickly, add `--seeds 42 --epochs 1` to training and `--seeds 42` to evaluation.

```bash
python -m ourodta.train --dataset davis --device cuda
python -m ourodta.reproduce --dataset davis --weights outputs/weights
```

For a cold split or an ablation, pass the same dataset, split and method to both commands.

```bash
python -m ourodta.train --dataset kiba --split cold_drug --device cuda
python -m ourodta.reproduce --dataset kiba --split cold_drug --weights outputs/weights

python -m ourodta.train --dataset davis --method ouro_gated --device cuda
python -m ourodta.reproduce --dataset davis --method ouro_gated --weights outputs/weights
```

Training uses Adam and minimizes affinity MSE. The regression head has hidden widths of 1,024, 512 and 256, with ReLU and dropout after each hidden layer. Each seed selects its epoch by minimum validation MSE and saves its learning curve alongside the weights. Evaluation reads the test rows in a separate command.

| Dataset and split                        | Batch | Learning rate | Head dropout | Max epochs | Validate every | Patience in checks |
| ---------------------------------------- | ----: | ------------: | -----------: | ---------: | -------------: | -----------------: |
| Davis warm, KIBA warm and KIBA cold drug |   256 |       0.00035 |         0.15 |        240 |              3 |                 16 |
| BindingDB warm                           |   256 |       0.00050 |         0.30 |        240 |              3 |                 16 |
| Davis cold drug and cold target          |    32 |       0.00020 |         0.30 |        500 |             20 |                  5 |
| KIBA cold target                         |   512 |       0.00020 |         0.30 |        120 |              2 |                 10 |

For the first two rows, validation on seed 4221 selected the training recipe. Each fit standardizes frozen features over distinct training entities and labels over training rows. A plateau scheduler reduces the learning rate. The saved weights incorporate the scaling so that inference accepts the original features. The remaining settings use the raw scale and a fixed learning rate.

The compact trainer uses one batch sampler across experiments. Three Davis cold-start runs (seed 4221 on both splits and seed 42 on unseen drugs) used a different initialization and loading path in the original experiments. Use the supplied checkpoints to replay those runs. Fresh training can also vary across devices and library versions.

</details>

## 📁 Project structure

```text
OuroDTA/
├── ourodta/       # Model, ablation branches, training, evaluation and prediction
├── data/          # Entity maps, fixed interaction tables and Davis features
├── weights/       # Three Davis warm checkpoints
├── reference/     # Test predictions and per-seed metrics for all 48 runs
├── assets/        # Model diagram
└── extra/         # Additional data and weights after extracting the release archive
```

## Data and evaluation protocol

The three datasets contain **202,270 observations**. Davis uses pKd, KIBA uses the integrated activity score and BindingDB uses the released IC₅₀-derived score. We retain the original numeric labels and repeated observations. Compare scores within a dataset.

| Dataset   | Observations | Unique SMILES | Unique sequences |
| --------- | -----------: | ------------: | ---------------: |
| Davis     |       30,060 |            68 |              379 |
| KIBA      |      118,386 |         2,037 |              229 |
| BindingDB |       53,824 |        16,186 |            1,709 |

- **Released split** (`warm`). The test rows match the DeepDTAGen release. We reserve 10% of distinct SMILES–sequence pairs from the training file for validation using seed 4221. The training and test files share 595 exact pairs in Davis, 520 in KIBA and 15 in BindingDB. All released test observations contribute equally.
- **Unseen drugs and targets** (`cold_drug`, `cold_target`). For Davis and KIBA, the held-out entities are distinct SMILES or exact protein sequences. We reconstructed the 20% entity holdout with seed 42 and matched the ordered labels to the source data for DeepDTAGen Supplementary Fig. 18. We reserve 10% of the remaining entities for validation using seed 4221, then refit on all non-test rows for the selected epoch count. BindingDB is evaluated on its released test set.
- **Metrics**. We report MSE, RMSE, MAE, Pearson, Spearman and concordance index (CI). CI counts every unequal-label pair once and awards half credit for tied predictions. Within each target, repeated drug measurements are averaged before ranking. Macro averages include targets with at least three compounds and two distinct labels. Spearman also requires nonconstant predictions. Average precision (AP) uses Davis pKd > 7 or KIBA score > 12.

In each dataset directory, `drug_id` and `target_id` index the molecule and protein tables. The pair `(source_split, source_row)` identifies each observation. The split columns in `interactions.csv.gz` assign rows to training, validation or test. In `reference/predictions.npz`, each `dataset.split.method` array follows the filtered test rows in file order. The `seeds` array gives the column order.

## Acknowledgments

We thank the authors of [Ouroboros](https://github.com/Wang-Lin-boop/Ouroboros) and [ESM-2](https://huggingface.co/facebook/esm2_t36_3B_UR50D) for releasing their pretrained models.
