# DeblurGAN-v2 Training Strategy Experiment

Two fine-tuning strategies for DeblurGAN-v2 (FPN generator + MobileNetV3-Large backbone) are trained
on RealBlur-J and compared quantitatively (PSNR/SSIM) and qualitatively.

- **Experiment 1**: standard fine-tuning on full RealBlur-J image pairs, random 512x512 crops.
- **Experiment 2**: 16x16 patch-grid training. Each training sample is one grid cell ("parsel") plus a
  half-parsel margin of context on every side (so the model always sees a 2x2-parsel area = 4 parsels).
  The 4-parsel crop is upscaled 2x with a GPU-friendly super-resolution filter (ESPCN), the network
  predicts the deblurred version of the whole 4-parsel area, and only the center parsel (average-pooled
  back down 2x) is kept as the output.

All code lives in a single Colab notebook: [`DeblurGANv2_Experiment.ipynb`](DeblurGANv2_Experiment.ipynb).

Runtime: Google Colab, A100 GPU, Python 3.12.

## Test result images

A zip with the qualitative comparison figures (blur input / sharp target / experiment 1 output /
experiment 2 output, side by side, for 20 random test samples) produced by this notebook:

[Test result images (Google Drive)](https://drive.google.com/file/d/1JF1Kr13SDNAcGx_djNsa6Hs4RHQtx4eI/view?usp=sharing)

## Architecture

FPN generator on a MobileNetV3-Large backbone (torchvision, ImageNet-pretrained) + a relativistic
triple-scale PatchGAN discriminator (local / mid / global receptive fields).

> The official DeblurGAN-v2 pretrained checkpoint only exists for Inception-ResNet-v2 and MobileNetV2
> backbones, so there is no official MobileNetV3 checkpoint to fine-tune from. Both experiments start
> the backbone from ImageNet weights and train the FPN head + backbone together from scratch on top of
> that, for a fair comparison.

**Losses**
- Perceptual loss (VGG19 up to conv3_3) + pixel MSE, matching the paper's "MSE Loss" ablation component.
- Relativistic LS adversarial loss (RaGAN-LS), with a short `ImagePool` history buffer per discriminator
  scale so the relativistic average isn't just the current batch.

## Dataset

[RealBlur-J](https://github.com/rimchang/RealBlur) — pulled directly from the sources listed in the
authors' repo (no Drive dependency required by the pipeline itself; the notebook's dataset cell as
written mounts Drive because that's where the archive was staged). Train/test pairing uses the
official pair-list `.txt` files (`gt_path blur_path` per line) fetched from the authors' repo, since
RealBlur isn't a simple `blur/` + `sharp/` folder match like GoPro. 200 pairs are held out from the
train split for validation during fine-tuning.

## Experiment 1 — full-image fine-tuning

- Random 512x512 crop (divisible by 32, the MobileNetV3 stride budget) + synchronized horizontal flip.
- Mixed precision (AMP) training on A100.
- Adam optimizer, `lr=1e-4`, `betas=(0.5, 0.999)`, cosine annealing LR schedule.
- 40 epochs, batch size 64.

## Experiment 2 — 16x16 patch-grid + half-parsel context + GPU 2x super-res

For a working resolution `H x W` the grid step ("parsel") is `p = H / 16`. For each grid cell:

1. Crop a `2p x 2p` window (the parsel plus a half-parsel margin of context on every side, zero-padded
   at image borders).
2. Upscale it 2x with a texture-preserving filter (OpenCV `dnn_superres`, ESPCN x2, run on CPU — see
   note below) to `4p x 4p`.
3. Run it through the same generator architecture as Experiment 1.
4. Keep only the center 50% of the output (`2p x 2p`, the upscaled center parsel).
5. Average-pool that 2x back down to `p x p` — the network's effective target is always the plain,
   non-upscaled sharp parsel.

`p = 96` is the smallest parsel size for which all three discriminator scales still produce a
non-degenerate (>1px) score map, so the working resolution is fixed at `H = W = 16 * 96 = 1536`.

> ESPCN runs on CPU, not CUDA, on purpose: `dnn_superres` has no batched API (one image per call), so a
> "GPU" version would just add a kernel-launch + CPU↔GPU sync per single ~96x96 patch — slower than the
> transfer overhead saves — and would also force `num_workers=0` (CUDA doesn't survive DataLoader worker
> forks), killing CPU-side parallelism. ESPCN is tiny enough that plain CPU across several DataLoader
> workers comfortably keeps up with the GPU training step instead of stalling it.

- 4000 samples/epoch (train), 400 samples/epoch (val), one random grid cell per sample.
- Adam optimizer, `lr=1e-4`, `betas=(0.5, 0.999)`, cosine annealing LR schedule.
- 40 epochs, batch size 16.
- Fresh generator/discriminator instances, same ImageNet-backbone starting point as Experiment 1.

## Evaluation

- **Qualitative**: full-image reconstruction from Experiment 2's patches (`reconstruct_patchwise`
  tiles the whole 16x16 grid and stitches the parsels back together) vs. Experiment 1's direct
  full-image output, side by side with the blur input and sharp target, for 20 random test samples.
  Saved as PNGs and bundled into a downloadable zip.
- **Quantitative**: PSNR and SSIM (`torchmetrics`) on up to 100 held-out RealBlur-J test pairs, at the
  same `1536x1536` ground-truth resolution for both models so the numbers are directly comparable.
  Experiment 2's reconstruction does 256 forward passes per image (16x16 grid), so the eval sample
  count is capped by default.
- Before evaluation, `InstanceNorm2d.eps` is raised from its default to `1` on both trained generators.
  `track_running_stats=True` means eval mode already uses accumulated running stats instead of each
  image's own stats (safe — no per-image blow-up on dark scenes — but can wash out contrast/color a
  bit); raising `eps` is a runtime constant, not a learned weight, so it can be tuned on the
  already-trained model without retraining, and keeps colors closer to normal.

## Results

Measured on 100 held-out RealBlur-J test pairs at `1536x1536` resolution (A100 GPU run):

| Model | PSNR | SSIM |
|---|---|---|
| Experiment 1 (full-image) | 25.49 ± 2.66 | 0.8112 ± 0.0802 |
| Experiment 2 (patch-grid) | 27.58 ± 3.20 | 0.8431 ± 0.0764 |
| **Delta (Exp. 2 − Exp. 1)** | **+2.09** | **+0.0320** |

The 16x16 patch-grid training strategy (Experiment 2) outperforms plain full-image fine-tuning
(Experiment 1) on both PSNR and SSIM.

## Notebook structure

| Section | Contents |
|---|---|
| 1. Environment setup | Dependencies (`gdown`, `torchmetrics`, `opencv-contrib-python-headless`), device setup |
| 2. Dataset | RealBlur-J download + train/val/test pair lists |
| 3. Architecture | FPN generator (MobileNetV3-Large backbone) + multi-scale discriminator |
| — | Perceptual + RaGAN-LS losses, `ImagePool` |
| 4. Backbone initialization | ImageNet-pretrained backbone shared by both experiments |
| 5. Experiment 1 | Full-image fine-tuning: dataset, training loop, run |
| 6. Experiment 2 | Patch-grid fine-tuning: ESPCN setup, dataset, patch forward pass, training loop, run |
| 7. Qualitative comparison | Full-image reconstruction, side-by-side figures, zip export |
| — | Quantitative PSNR/SSIM comparison on the test set |

## Requirements

```
pip install -r requirements.txt
```

`torch` and `torchvision` are already present on Colab; the notebook's setup cell only installs the
extra packages (`gdown`, `torchmetrics`, `opencv-contrib-python-headless`) on top of that.

## License

This repository's own code is released under the [MIT License](LICENSE).

The generator/discriminator architecture is a re-implementation of **DeblurGAN-v2** (Kupyn et al.,
"DeblurGAN-v2: Deblurring (Orders-of-Magnitude) Faster and Better", ICCV 2019) — see the LICENSE file
for details. No official DeblurGAN-v2 pretrained weights are used (none exist for a MobileNetV3
backbone); the backbone is initialized from torchvision's ImageNet-pretrained MobileNetV3-Large weights
(BSD-3-Clause).
