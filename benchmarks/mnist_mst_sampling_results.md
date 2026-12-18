# Sampled MSTs on MNIST

Pilot: one seeded sample of 4,096 MNIST training images, PCA-50, 200 CPU epochs.
Each row used the same graph and initial layout as its same-tree controls.
Every run used the existing 600-step checkpointed refinement; no label information was used.
Graph time is shared within each tree count; the first build may include warm-up.
Observed single-run timings are not scaling estimates.

| Built | Trees per epoch | Build (s) | Layout (s) | Refine (s) | Total (s)* | Recall@10 before | Recall@10 after |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 5 | Usual schedule | 0.92 | 1.40 | 5.81 | 8.13 | 24.48% | 44.11% |
| 5 | 3 | 0.92 | 1.96 | 5.92 | 8.81 | 23.67% | 43.82% |
| 5 | 4 | 0.92 | 2.73 | 5.92 | 9.57 | 23.09% | 43.26% |
| 30 | Usual schedule | 0.46 | 2.37 | 5.50 | 8.34 | 20.01% | 40.42% |
| 30 | 3 | 0.46 | 1.85 | 6.07 | 8.38 | 20.48% | 40.94% |
| 30 | 4 | 0.46 | 2.32 | 5.43 | 8.22 | 19.96% | 40.50% |
| 128 | Usual schedule | 5.81 | 3.20 | 6.16 | 15.17 | 18.70% | 41.64% |
| 128 | 3 | 5.81 | 1.61 | 6.28 | 13.70 | 19.90% | 42.05% |
| 128 | 4 | 5.81 | 2.47 | 6.06 | 14.34 | 18.97% | 41.24% |

*Sum of the three measured stages; excludes PCA and initial layout.

Sampling three ranks cut layout time at 30 and 128 trees, but the usual five-tree schedule had the best recall and was faster overall in this pilot. Four sampled ranks did not beat three after refinement at any tested build size.

Reproduce with `python -m benchmarks.mnist_mst_sampling mnist.npz --output results.json` from the repository root. The Keras MNIST archive SHA-256 was `731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1`.

## Automatic sampling: Mac rerun

Same 4,096 images, seed, PCA-50, 200 epochs and refinement, rerun on a Mac CPU. Automatic mode leaves the schedule alone at 10 trees or fewer; above it, use the first tree plus four sampled ranks.

| Built | Schedule | Build (s) | Layout (s) | Refine (s) | Recall@10 before | Recall@10 after |
|---:|:---|---:|---:|---:|---:|---:|
| 5 | automatic | 0.59 | 0.57 | 2.54 | 24.46% | 44.01% |
| 10 | automatic | 0.06 | 0.72 | 2.43 | 22.37% | 42.40% |
| 100 | disabled | 1.39 | 1.41 | 2.42 | 17.18% | 40.05% |
| 100 | automatic | 1.39 | 1.15 | 2.48 | 17.42% | 40.29% |

At 100 trees sampling saved 19% of layout time, not build time. The three measured stages together fell from 5.21 to 5.01 seconds. Five trees retained the highest recall. One seed; timings do not establish a scaling law.
