# Audio-guided video frame interpolation

**When two video frames are seconds apart, can audio-guided ASVFI predict the missing middle frame more accurately than video-only PerVFI?**

![The first and last frames show an archer drawing and releasing a bow. Below them, ASVFI blurs the archer, PerVFI places the hand near the head, and the actual midpoint shows the hand farther forward.](results/archery.png)

Look at the hand nearest the archer’s face. PerVFI preserves a sharp silhouette but places the hand too far back. In ASVFI’s frame, the arm is too blurred to locate precisely. The original recording shows the hand reaching forward. [Report, Figure 2](https://andyko208.github.io/me/documents/project_report-AGVFI.pdf#page=3)

## Findings

**The experiment did not support our hypothesis that audio-guided ASVFI would outperform video-only PerVFI.** PerVFI led on all four reported metrics. Because the models also differed in architecture, we could not determine whether sound helped ASVFI.

We adapted ASVFI from videos of speakers to UCF-101 action clips. Given two frames seconds apart, the model uses the soundtrack to predict the frame halfway between them. We compared each prediction with the frame from the original recording.

[Project report](https://andyko208.github.io/me/documents/project_report-AGVFI.pdf) · [Model implementation](asvfi/model.py)

## Results on UCF-101

The original study used 5,469 training clips and assigned 1,368 clips to the test split. Arrows show which direction is better.

| Model | PSNR ↑ (dB) | SSIM ↑ | FloLPIPS ↓ | FVD ↓ |
| --- | ---: | ---: | ---: | ---: |
| PerVFI · video only | 17.148 | 0.573 | 0.177 | 801.894 |
| ASVFI · video + audio | 12.541 | 0.420 | 0.353 | 2,158.594 |

PerVFI led by **4.607 dB in PSNR and 0.153 in SSIM**, which measure agreement with the recorded frame. It also led on both video-quality measures, FloLPIPS and FVD.

Within ASVFI, AdamW scored 0.372 dB higher in PSNR and 0.005 higher in SSIM than Adam. The table shows the AdamW run. [Report, Tables 1–2](https://andyko208.github.io/me/documents/project_report-AGVFI.pdf#page=6)

## Limitations

- **Training was brief.** Rapid overfitting led us to limit ASVFI training to one epoch. Memory limited the batch size to one clip.
- **The test set influenced training.** The original code used test loss to adjust the learning rate, weakening the independence of the reported scores.
- **Saved models were incomplete.** The original checkpoints omitted attention weights, so reloading them could change predictions.

## How to investigate and narrow the gap

1. **Isolate the effect of sound.** Train ASVFI twice with the same clips, seed and training budget. Use the soundtrack in one run and zero audio features in the other. Score both alongside PerVFI on the same held-out clips.
2. **Address overfitting and memory limits.** Test a smaller video encoder and accumulate gradients across clips to increase the effective batch size. Change one setting at a time and select it using validation loss.
3. **Measure motion directly.** On clips with a clearly audible action, annotate the hand or object at the midpoint. Compare position errors across models and count predictions too blurred to locate.

## Run the revised ASVFI comparison

**Results are pending.** The revised code saves attention weights and uses a separate validation split. The commands below train two ASVFI variants for 10 epochs and report PSNR and SSIM. The `video-only` run is ASVFI with zero audio features. PerVFI predictions must be supplied separately.

Unpack [UCF-101](https://www.crcv.ucf.edu/data/UCF101.php) into `data/UCF-101/<category>/<clip_id>.avi`. Extraction requires FFmpeg and ffprobe. Training downloads VGGish weights and needs about 6 GB of checkpoint storage per model plus temporary space. Older checkpoints lack attention weights and require retraining.

```bash
conda env create -f asvfi.yaml
conda activate asvfi
python scripts/prepare_data.py --root data --extract --seed 42
for method in audio-guided video-only; do
  python -m asvfi.train --manifest data/UCF-101_split.csv --method "$method" --epochs 10 --checkpoint "weights/$method.pth"
  python -m asvfi.predict --manifest data/UCF-101_split.csv --checkpoint "weights/$method.pth" --output runs/benchmark
done
python -m asvfi.evaluate --manifest data/UCF-101_split.csv --predictions runs/benchmark --output runs/scores
python scripts/make_figures.py --scores runs/scores/per_clip.csv --predictions runs/benchmark --output runs/scores
```

Clips from the same source group stay together. Validation loss selects each checkpoint. Evaluation scores both models on the same test clips. Use a fresh prediction directory for each comparison and check the exclusions before reporting the means.
