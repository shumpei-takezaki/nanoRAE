# 18. RAEv2: multi-layer encoder representations

- **Status:** done
- **Paper:** RAEv2 ([Improved Baselines with Representation Autoencoders](https://arxiv.org/abs/2605.18324)), Sec. 2, Eq. 1, Fig. 7,
  Tables 3 and 5; [official code](https://github.com/nanovisionx/RAEv2) (commit `8a0d238`)

## Goal

RAEv2 builds the latent from several encoder layers instead of the last one only. In the paper (DINOv3-L, DDT-XL, 80 epochs,
K ∈ {1, …, 10, 23} layers):

- reconstruction improves monotonically with K (rFID 0.60 → 0.18, PSNR 18.93 → 27.03 from K = 1 to 23);
- generation without guidance is best near K = 1 (gFID 1.50), and with guidance at K = 7 (1.06);
- linear probing barely changes.

We check whether the same holds on CIFAR-10 with the ViT-Tiny/4 encoder, with the best generator so far
(x-prediction + REPA head + REPA Guidance, [16](16_internal_guidance.md)).

## Setup

- **Encoder output:** as in the official code (`DINOv2MultiLayerSimpleAddEncoder`): the patch tokens of the chosen blocks, each with
  the encoder's final LayerNorm (no affine), averaged. The paper describes a sum of the last K layers; the code averages and takes
  every other block of the second half, so we follow the code. Our encoder has 12 blocks (0-11); the three settings map the official ones by ratio:

  | K | Blocks | Official equivalent | Token norm (raw latent) |
  |---|---|---|---:|
  | 1 | 11 | last layer (the latent of all other experiments) | 13.86 |
  | 4 | 5, 7, 9, 11 | K = 7 (`11.13.…23` of 24) | 12.63 |
  | 11 | 1-11 | K = 23 (all but the first block) | 11.89 |

  The token norm drops with K because averaged unit-variance tokens are not unit variance. The decoder's noise augmentation is added
  to the raw latent, so the same `noise_tau` (0.8) is relatively stronger for larger K, as in the official code.
- **Stage 1:** a new ViT-XL decoder for each K with the procedure of [01](01_stage1_decoder_capacity.md): 400 epochs without GAN, then
  100 epochs of GAN fine-tuning, bf16. Latent normalization statistics recomputed for each K.
- **Stage 2:** the model of [16](16_internal_guidance.md) (DiT<sup>DH</sup>-S, 512-wide head, x-prediction, base head after block 4),
  2000 epochs, on each K's latent. Sampled with REPA Guidance at w = 1 (no guidance), 2, 2.5, 3, 4.
- **Evaluation:** Stage 1 on CIFAR-10 test (10k) and train (50k); Stage 2 with 50k samples, FID against CIFAR-10 train, and IS.
  Final-epoch EMA weights. One seed. K = 1 is the existing XL decoder ([01](01_stage1_decoder_capacity.md)) and model ([16](16_internal_guidance.md)).

Configs: `configs/stage1/training/cifar_dinov2_k{4,11}_decXL_{nogan,gan_ft}.yaml`,
`configs/stage2/{training,sampling}/CIFAR10/DiTDH-S-h512-xpred-IG_dinov2-k{4,11}_decXL-gan.yaml`;
with the released weights: `configs/stage2/sampling/CIFAR10/DiTDH-S-h512-xpred-IG-K{4,11}_pretrained.yaml` ([weights.md](../weights.md#repa-guidance-internal-guidance))

## Results

### Stage 1 (XL decoder with GAN)

| K | test PSNR | SSIM | LPIPS | rFID | train PSNR | train LPIPS | train rFID (10k) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 22.35 | 0.835 | 0.102 | 5.71 | 31.84 | 0.014 | 0.89 (2.69) |
| 4 | 24.42 | 0.903 | 0.066 | 3.89 | 32.60 | 0.012 | 0.76 (2.38) |
| 11 | **28.27** | **0.964** | **0.032** | **2.34** | **34.77** | **0.009** | **0.60 (1.87)** |

- **Reconstruction improves with K on every metric, as in the paper.** Test PSNR gains 6 dB and test rFID drops from 5.71 to 2.34 at K = 11.
- The gain is much larger on test than on train (test PSNR +5.9 dB, train +2.9 dB): the train–test gap of the decoder
  ([01](01_stage1_decoder_capacity.md)) shrinks from 9.5 to 6.5 dB. The earlier layers keep more of the pixel information, so the
  decoder has less to memorize.

![reconstructions](../figures/18_multilayer/reconstructions.png)

(Top to bottom: CIFAR-10 test images, reconstructions with K = 1, 4, 11.)

### Stage 2 (REPA Guidance)

50k samples, FID / IS (w = 1 is no guidance):

| K | w = 1.0 | 2.0 | 2.5 | 3.0 | 4.0 |
|---|---:|---:|---:|---:|---:|
| 1 ([16](16_internal_guidance.md)) | 9.66 / 9.30 | 5.99 / 9.71 | 5.05 / 9.74 | 4.70 / 9.76 | 5.73 / 9.72 |
| 4 | **8.69** / 9.12 | 4.96 / 9.74 | 4.26 / 9.87 | 4.23 / **9.91** | 5.93 / 9.75 |
| 11 | 9.53 / 8.83 | 4.47 / 9.63 | **4.05** / 9.74 | 4.58 / 9.74 | 7.62 / 9.66 |

- **With guidance, more layers help: the best FID is 4.05 for K = 11** (w = 2.5), the best so far, against 4.23 for K = 4 (w = 3.0)
  and 4.70 for K = 1 (w = 3.0). The paper finds the best guided FID at the middle setting (K = 7 of 24), not at the largest. The gap
  between K = 4 and K = 11 is small (0.18, one seed, w searched on a coarse grid).
- **Without guidance, K = 4 is the best** (8.69, against 9.66 for K = 1 and 9.53 for K = 11). The paper finds K = 1 best without guidance.
- The best scale decreases with K (w = 3.0 for K = 1 and 4, 2.5 for K = 11), and K = 11 degrades fastest beyond it (7.62 at w = 4).
- The reconstruction improves a lot (rFID 5.71 → 2.34) but the best generation FID only by 0.65 (4.70 → 4.05).
- IS is lower for K = 11 without guidance (8.83 against 9.30 for K = 1) and about the same with guidance.

![samples](../figures/18_multilayer/samples.png)

(Top to bottom, two rows each: K = 1 at w = 3.0, K = 4 at w = 3.0, K = 11 at w = 2.5, each at its best scale; the same initial noise and labels.)

### Memorization

Same method as [05](05_stage2_model_size.md#memorization) (Gu et al. main criterion, Carlini et al. score as a supplement):

| Input | Gu: d1/d2 < 1/3 | Carlini: score < 1 | Carlini: distinct train images | Median d1 |
|---|---:|---:|---:|---:|
| CIFAR-10 test (reference) | 0.19% | 1.49% | 149 | 9.11 |
| K = 1, w = 1.0 ([16](16_internal_guidance.md)) | 0% | 0.040% | 18 | 8.85 |
| K = 1, w = 3.0 ([16](16_internal_guidance.md)) | 0% | 0.226% | 77 | 9.25 |
| K = 4, w = 1.0 | 0% | 0.034% | 17 | 8.83 |
| K = 4, w = 3.0 | 0% | 0.210% | 71 | 9.24 |
| K = 11, w = 1.0 | 0% | 0.038% | 16 | 8.60 |
| K = 11, w = 3.0 | 0% | 0.230% | 69 | 9.49 |

(w = 3.0 for every K; the best scale of K = 11, 2.5, was added after the memorization run.)

- **No sample is memorized by the Gu criterion** for any K. The Carlini rates are the same as for K = 1 and below the test-set reference.

![nearest neighbours](../figures/18_multilayer/memorization_nn.png)

(For each input, the 8 samples with the lowest Carlini score, above their nearest training images.)

## Notes

- One seed per run, and the guidance scale is searched only on the grid above.
- Each K has its own decoder and latent statistics, so the comparison includes the decoder training as well as the encoder output.
- Only the GAN-fine-tuned decoders are evaluated; linear probing of the combined features (paper Table 5) is not measured.
- Numbers: `docs/figures/18_multilayer/memorization.json`, `docs/figures/inception_score.json`.

## Reproduce

```bash
K=11   # or 4
for s in nogan gan_ft; do
  scripts/train_stage1.sh configs/stage1/training/cifar_dinov2_k${K}_decXL_$s.yaml dinov2_k${K}_decXL_$s
  PYTHONPATH=src uv run python src/extract_decoder.py --config configs/stage1/training/cifar_dinov2_k${K}_decXL_$s.yaml \
    --ckpt ckpts/stage1/dinov2_k${K}_decXL_$s/checkpoints/ep-last.pt --use-ema --out ckpts/stage1/dinov2_k${K}_decXL_$s/decoder_ema.pt
done
# evaluate / compute latent statistics with your own decoder: point pretrained_decoder_path in
# configs/stage1/pretrained/cifar_dinov2_k${K}_decXL_gan_ft.yaml to ckpts/stage1/dinov2_k${K}_decXL_gan_ft/decoder_ema.pt
scripts/eval_stage1.sh configs/stage1/pretrained/cifar_dinov2_k${K}_decXL_gan_ft.yaml dinov2_k${K}_decXL_gan_ft test
SAVE_FOLDER=cifar10_dinov2_k$K uv run torchrun --standalone --nproc_per_node=1 src/calculate_stat.py \
  --config configs/stage1/pretrained/cifar_dinov2_k${K}_decXL_gan_ft.yaml --data-path data/cifar10/train --sample-dir stats \
  --image-size 32 --per-proc-batch-size 500 --num-workers 4 --momentum 0.02
scripts/train_stage2.sh configs/stage2/training/CIFAR10/DiTDH-S-h512-xpred-IG_dinov2-k${K}_decXL-gan.yaml xpred_ig_ditdh_s_h512_k$K
scripts/eval_stage2.sh configs/stage2/sampling/CIFAR10/DiTDH-S-h512-xpred-IG_dinov2-k${K}_decXL-gan.yaml xpred_ig_ditdh_s_h512_k${K}_last_w2.5 2.5
```

The Stage 2 configs read the decoder from `ckpts/stage1/dinov2_k${K}_decXL_gan_ft/decoder_ema.pt` and the statistics from
`stats/cifar10_dinov2_k$K/`. The last argument of `eval_stage2.sh` is the guidance scale w.
