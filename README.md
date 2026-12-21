# CSI-StripeFormer

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-blue)](LICENSE)

[中文说明](README.zh-CN.md) · [Paper](https://www.chenhuangxun.com/files/infocom23-csistripeformer.pdf) · [Test results](results.csv) · [Weights](weights/) · [COST2100 Fixed](https://github.com/tangshunpu/COST2100_Outdoor)

Independent PyTorch reproduction of CSI-StripeFormer for massive MIMO channel feedback. We release six validation-selected models and compare their performance on the original CsiNet files and the regenerated Outdoor splits.

## Original COST2100

Test NMSE in dB, lower is better. The paper column comes from [Hu et al., INFOCOM 2023, Table I, “Ours”](https://www.chenhuangxun.com/files/infocom23-csistripeformer.pdf#page=8). Δ is our score minus the paper value. Each row uses a separate model trained for 1,000 epochs with seed 42.

| Scenario | Feedback | Real values | Paper | Reproduction | Δ (dB) | Best epoch |
|---|---:|---:|---:|---:|---:|---:|
| Indoor | 1/4 | 512 | −26.24 | [−21.144](weights/original-in-cr4.pt) | +5.096 | 635 |
| Indoor | 1/16 | 128 | −16.80 | [−16.988](weights/original-in-cr16.pt) | −0.188 | 635 |
| Outdoor | 1/4 | 512 | −22.50 | [−23.084](weights/original-out-cr4.pt) | −0.584 | 975 |
| Outdoor | 1/16 | 128 | −18.86 | [−20.318](weights/original-out-cr16.pt) | −1.458 | 995 |

The largest discrepancy is Indoor 1/4, where our NMSE is 5.096 dB higher. We reproduced two of the five ratios in Table I. For 1/8, 1/32 and 1/64 the paper reports Indoor / Outdoor values of −22.29 / −20.35, −12.48 / −16.86 and −9.37 / −14.89 dB, respectively.

## COST2100 Fixed

In the [original Outdoor files we used](https://github.com/tangshunpu/COST2100_Outdoor/blob/main/metadata/original.sha256), all 30,000 validation rows and all 20,000 test rows also occur in training. The [split audit](https://github.com/tangshunpu/COST2100_Outdoor#why-regenerate-outdoor) compares SHA-256 hashes of float32 `HT` rows. This observation applies to the public files we checked. We cannot verify the exact files used by the paper's authors.

COST2100 Fixed keeps Indoor unchanged and regenerates all 150,000 Outdoor samples with disjoint splits. **Zero-shot** tests the original Outdoor weights unchanged. **FT100** starts with those weights and fine-tunes on the corrected training set for 100 epochs per candidate learning rate. We select both the rate and epoch by the lowest corrected validation NMSE.

| Outdoor | Original | Fixed zero-shot | Fixed FT100 | FT100 epoch | Gain over zero-shot |
|---|---:|---:|---:|---:|---:|
| 1/4 | −23.084 | −4.470 | [−12.209](weights/ft100-out-cr4.pt) | 85 | 7.739 dB |
| 1/16 | −20.318 | −2.258 | [−5.128](weights/ft100-out-cr16.pt) | 45 | 2.870 dB |

Changing the test set alone raises NMSE by **18.615 dB at 1/4** and **18.060 dB at 1/16**. These differences use unrounded scores. Regeneration can also change the channel distribution, so this comparison cannot isolate the effect of overlap.

## Reproduce the scores

Use Python 3.10+ and install PyTorch for your hardware. We verified the weights with Python 3.12, PyTorch 2.11, NumPy 1.26 and SciPy 1.17. CUDA is used when available.

```bash
git clone https://github.com/tangshunpu/CSI-StripeFormer.git
cd CSI-StripeFormer
python -m pip install -r requirements.txt
sha256sum -c weights/SHA256SUMS
python -m unittest discover -s tests
```

Download the [CsiNet files](https://github.com/sydney222/Python_CsiNet#step2-data-preparation) into `COST2100/`. Extract [COST2100 Fixed](https://github.com/tangshunpu/COST2100_Outdoor#downloads) into `COST2100-Fixed/`. For the Outdoor-only archive, use `cost2100-calibrated-ft/data/` instead. Point each argument at the folder containing the MAT files.

```bash
# Run either suite separately or both together. No training is required.
python evaluate.py --original COST2100 --fixed COST2100-Fixed

# Score a single model. The checkpoint supplies the scenario and ratio.
python evaluate.py --data COST2100-Fixed --checkpoint weights/ft100-out-cr4.pt
```

The suites compare against [results.csv](results.csv) with tolerances of 0.01 dB for NMSE and 0.0001 for ρ. The CSV includes the selected epoch, the validation score used to select that model, and the SHA-256 of its source checkpoint. The released files omit optimizer state and run paths. Use [SHA256SUMS](weights/SHA256SUMS) to verify these exports.

### Metric

For `in` or `out`, we reshape `HT` from `DATA_Htest{scenario}.mat` to `N × 2 × 32 × 32` and subtract 0.5 from both real and imaginary channels. For each sample we divide squared reconstruction error by squared channel norm. We average the linear ratios over consecutive groups of 200, convert each mean to dB and average the 100 test groups. Validation uses 150 groups. This follows our [DCRNetV2](https://github.com/tangshunpu/DCRNetV2) protocol. The paper gives the linear expectation in Eq. 14. We also print `global`, which converts the full-split mean to dB once.

The evaluator uses `HF_all` in `DATA_HtestF{scenario}_all.mat` for the frequency-domain correlation ρ over the first 125 tones. Use `--batch-size` from 1 to 200 to reduce evaluation memory while preserving the metric groups.

## Training

```bash
python train.py --data COST2100 --scenario in --cr 4 --output runs/in-cr4
python train.py --data COST2100 --scenario out --cr 16 --output runs/out-cr16

# Use the selected learning rate for corrected Outdoor.
python train.py --data COST2100-Fixed --scenario out --cr 4 \
  --finetune-from weights/original-out-cr4.pt --output runs/ft100-cr4
python evaluate.py --data COST2100-Fixed --checkpoint runs/ft100-cr4/best.pt
```

`train.py` reads only `DATA_Htrain{scenario}.mat` and `DATA_Hval{scenario}.mat`. Choose `--scenario in` or `out` and `--cr` 4, 8, 16, 32 or 64. Use a new `--output` for each run. Add `--resume` to the same command to restore `last.pt`. The lowest validation NMSE determines `best.pt`. Override `--epochs`, `--batch-size`, `--lr` or `--seed` as needed.

| Recipe | Epochs | Batch | Peak LR | Warmup | Cosine floor | Validation |
|---|---:|---:|---:|---:|---:|---|
| Indoor | 1,000 | 400 | 2e-4 | 30 | 5e-6 | First, every 5, last |
| Outdoor | 1,000 | 200 | 1e-4 | 30 | 5e-6 | First, every 5, last |
| Outdoor `--finetune-from` | 100 | 200 | 1e-3 | 3 | 2e-6 | Every epoch |

All recipes use Adam, MSE, seed 42 and per-step scheduling. For FT100 we tried peak rates {1e-3, 4e-3} at 1/4 and {2e-4, 1e-3} at 1/16. Both selected 1e-3. FT100 used BF16 forward passes, FP32 weights and loss, and fused Adam on CUDA. The training script uses FP32 when CUDA BF16 is unavailable. CUDA allows TF32. Training can vary across devices and software versions.

[Our implementation](models/stripeformer.py) follows Figs. 5–7 and Sec. V-A. With embedding dimension 128, patches are 4 × 4 indoors and 2 × 2 outdoors. Our choices include a 4× GELU MLP, stripe-local depthwise positional convolutions, shared query/key projections for both cross-attention directions, and an initial output BatchNorm scale of 0.025. Indoor augmentation applies horizontal and vertical flips and phase rotation independently per sample, plus mixup (Beta 0.2, 0.2) and Gaussian noise (σ = 0.001) per batch. Each operation has probability 0.5.

## Citation and license

Please cite [the original paper](https://doi.org/10.1109/INFOCOM53939.2023.10229094) for the architecture. This independent implementation and its repository materials are released under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE). Third-party materials, including linked datasets, retain their own terms. This change does not alter the terms of earlier MIT-licensed revisions.

```bibtex
@inproceedings{hu2023csistripeformer,
  title = {{CSI-StripeFormer}: Exploiting Stripe Features for {CSI} Compression in Massive {MIMO} System},
  author = {Hu, Qingyong and Kang, Hua and Chen, Huangxun and Huang, Qianyi and Zhang, Qian and Cheng, Min},
  booktitle = {IEEE INFOCOM 2023 - IEEE Conference on Computer Communications},
  year = {2023},
  doi = {10.1109/INFOCOM53939.2023.10229094}
}
```
