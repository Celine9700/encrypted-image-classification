# Project background

**Large-Scale Encrypted Image Classification**

McMaster University

Dr. Wenbo He supervised the original project.

The original project explored cloud preprocessing and classification of
encrypted images. This reconstruction uses new code and public data.
The results reported here come from the experiments in this repository.

## Research context

McMaster's [CryptoEyes publication record](https://experts.mcmaster.ca/scholarly-works/2088722)
describes a two-stream approach to encrypted image classification that
uses contour information. W. He, S. Li, W. Wang, M. Wei and B. Qiu
published that work at IEEE INFOCOM 2021
([DOI](https://doi.org/10.1109/INFOCOM42981.2021.9488738)).

Here the dual-stream network learns from intensities and signed gradients
inside a trusted training environment. A separate polynomial CNN supports
encrypted evaluation through [TenSEAL](https://github.com/OpenMined/TenSEAL).
The two paths have different trust assumptions. This project does not
implement the paper's secret-sequence protocol or reproduce its results.

## Scope of the reconstruction

| Component | Engineering question | Evidence |
| --- | --- | --- |
| Preprocessing | Can image decoding and padding run with bounded concurrency? | Folder and split validation tests |
| Storage | Can a client detect an altered or incomplete shard? | Wrong-key, truncation and substitution tests |
| Classification | Does a contour branch improve the residual baseline? | Matched validation and test splits |
| Distillation | Can the compact network retain more accuracy with a teacher? | Equal-budget comparison with and without soft targets |
| Encrypted evaluation | Does ciphertext evaluation preserve the selected class? | Client-decrypted scores compared with frozen PyTorch weights |

The Git dates illustrate the sequence of project milestones. The code and
benchmarks were reconstructed in December 2026.
