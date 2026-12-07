# Assignment 2 — measured execution results

## Slurm execution status

Course partitions were rejected because this account's budget covers standard partitions. CPU uses rome; GPU uses gpu_h100. These are not course-partition measurements.

```text
JobID|Submit|Start|End|Elapsed|State|ExitCode
30276909|2026-12-06T18:24:19|2026-12-06T18:24:21|2026-12-06T18:24:38|00:00:17|COMPLETED|0:0
30276909.batch|2026-12-06T18:24:21|2026-12-06T18:24:21|2026-12-06T18:24:38|00:00:17|COMPLETED|0:0
30276909.extern|2026-12-06T18:24:21|2026-12-06T18:24:21|2026-12-06T18:24:38|00:00:17|COMPLETED|0:0
30277029|2026-12-06T18:26:56|2026-12-06T18:26:56|2026-12-06T18:27:15|00:00:19|COMPLETED|0:0
30277029.batch|2026-12-06T18:26:56|2026-12-06T18:26:56|2026-12-06T18:27:15|00:00:19|COMPLETED|0:0
30277029.extern|2026-12-06T18:26:56|2026-12-06T18:26:56|2026-12-06T18:27:15|00:00:19|COMPLETED|0:0
30277036|2026-12-06T18:26:58|2026-12-06T18:28:23|2026-12-06T18:33:33|00:05:10|CANCELLED by 63221|0:0
30277036.batch|2026-12-06T18:28:23|2026-12-06T18:28:23|2026-12-06T18:33:34|00:05:11|CANCELLED|0:15
30277036.extern|2026-12-06T18:28:23|2026-12-06T18:28:23|2026-12-06T18:33:34|00:05:11|COMPLETED|0:0
30277036.0|2026-12-06T18:31:33|2026-12-06T18:31:33|2026-12-06T18:31:33|00:00:00|COMPLETED|0:0
30277036.1|2026-12-06T18:32:05|2026-12-06T18:32:05|2026-12-06T18:32:05|00:00:00|COMPLETED|0:0
30277040|2026-12-06T18:26:59|2026-12-06T18:30:05|2026-12-06T18:30:30|00:00:25|COMPLETED|0:0
30277040.batch|2026-12-06T18:30:05|2026-12-06T18:30:05|2026-12-06T18:30:30|00:00:25|COMPLETED|0:0
30277040.extern|2026-12-06T18:30:05|2026-12-06T18:30:05|2026-12-06T18:30:30|00:00:25|COMPLETED|0:0
30277043|2026-12-06T18:27:00|None|2026-12-06T18:33:50|00:00:00|CANCELLED by 63221|0:0
30277041_0|2026-12-06T18:27:00|2026-12-06T18:30:39|2026-12-06T18:30:56|00:00:17|COMPLETED|0:0
30277041_0.batch|2026-12-06T18:30:39|2026-12-06T18:30:39|2026-12-06T18:30:56|00:00:17|COMPLETED|0:0
30277041_0.extern|2026-12-06T18:30:39|2026-12-06T18:30:39|2026-12-06T18:30:56|00:00:17|COMPLETED|0:0
30277041_1|2026-12-06T18:27:00|2026-12-06T18:31:13|2026-12-06T18:31:33|00:00:20|COMPLETED|0:0
30277041_1.batch|2026-12-06T18:31:13|2026-12-06T18:31:13|2026-12-06T18:31:33|00:00:20|COMPLETED|0:0
30277041_1.extern|2026-12-06T18:31:13|2026-12-06T18:31:13|2026-12-06T18:31:33|00:00:20|COMPLETED|0:0
30277041_2|2026-12-06T18:27:00|2026-12-06T18:31:13|2026-12-06T18:31:29|00:00:16|COMPLETED|0:0
30277041_2.batch|2026-12-06T18:31:13|2026-12-06T18:31:13|2026-12-06T18:31:29|00:00:16|COMPLETED|0:0
30277041_2.extern|2026-12-06T18:31:13|2026-12-06T18:31:13|2026-12-06T18:31:29|00:00:16|COMPLETED|0:0
30277041_3|2026-12-06T18:27:00|2026-12-06T18:31:47|2026-12-06T18:32:05|00:00:18|COMPLETED|0:0
30277041_3.batch|2026-12-06T18:31:47|2026-12-06T18:31:47|2026-12-06T18:32:05|00:00:18|COMPLETED|0:0
30277041_3.extern|2026-12-06T18:31:47|2026-12-06T18:31:47|2026-12-06T18:32:05|00:00:18|COMPLETED|0:0
30277041_4|2026-12-06T18:27:00|2026-12-06T18:31:47|2026-12-06T18:32:13|00:00:26|COMPLETED|0:0
30277041_4.batch|2026-12-06T18:31:47|2026-12-06T18:31:47|2026-12-06T18:32:13|00:00:26|COMPLETED|0:0
30277041_4.extern|2026-12-06T18:31:47|2026-12-06T18:31:47|2026-12-06T18:32:13|00:00:26|COMPLETED|0:0
30277041_5|2026-12-06T18:27:00|2026-12-06T18:32:21|2026-12-06T18:32:39|00:00:18|COMPLETED|0:0
30277041_5.batch|2026-12-06T18:32:21|2026-12-06T18:32:21|2026-12-06T18:32:39|00:00:18|COMPLETED|0:0
30277041_5.extern|2026-12-06T18:32:21|2026-12-06T18:32:21|2026-12-06T18:32:39|00:00:18|COMPLETED|0:0
30277041_6|2026-12-06T18:27:00|2026-12-06T18:32:21|2026-12-06T18:32:38|00:00:17|COMPLETED|0:0
30277041_6.batch|2026-12-06T18:32:21|2026-12-06T18:32:21|2026-12-06T18:32:38|00:00:17|COMPLETED|0:0
30277041_6.extern|2026-12-06T18:32:21|2026-12-06T18:32:21|2026-12-06T18:32:38|00:00:17|COMPLETED|0:0
30277041_7|2026-12-06T18:27:00|2026-12-06T18:32:55|2026-12-06T18:33:12|00:00:17|COMPLETED|0:0
30277041_7.batch|2026-12-06T18:32:55|2026-12-06T18:32:55|2026-12-06T18:33:12|00:00:17|COMPLETED|0:0
30277041_7.extern|2026-12-06T18:32:55|2026-12-06T18:32:55|2026-12-06T18:33:12|00:00:17|COMPLETED|0:0
30277041_8|2026-12-06T18:27:00|2026-12-06T18:32:55|2026-12-06T18:33:13|00:00:18|COMPLETED|0:0
30277041_8.batch|2026-12-06T18:32:55|2026-12-06T18:32:55|2026-12-06T18:33:13|00:00:18|COMPLETED|0:0
30277041_8.extern|2026-12-06T18:32:55|2026-12-06T18:32:55|2026-12-06T18:33:13|00:00:18|COMPLETED|0:0
30277041_9|2026-12-06T18:27:00|2026-12-06T18:33:30|2026-12-06T18:33:46|00:00:16|COMPLETED|0:0
30277041_9.batch|2026-12-06T18:33:30|2026-12-06T18:33:30|2026-12-06T18:33:46|00:00:16|COMPLETED|0:0
30277041_9.extern|2026-12-06T18:33:30|2026-12-06T18:33:30|2026-12-06T18:33:46|00:00:16|COMPLETED|0:0
30277041_10|2026-12-06T18:27:00|2026-12-06T18:33:30|2026-12-06T18:33:50|00:00:20|COMPLETED|0:0
30277041_10.batch|2026-12-06T18:33:30|2026-12-06T18:33:30|2026-12-06T18:33:50|00:00:20|COMPLETED|0:0
30277041_10.extern|2026-12-06T18:33:30|2026-12-06T18:33:30|2026-12-06T18:33:51|00:00:21|COMPLETED|0:0
30277041_11|2026-12-06T18:27:00|2026-12-06T18:34:04|2026-12-06T18:34:21|00:00:17|COMPLETED|0:0
30277041_11.batch|2026-12-06T18:34:04|2026-12-06T18:34:04|2026-12-06T18:34:21|00:00:17|COMPLETED|0:0
30277041_11.extern|2026-12-06T18:34:04|2026-12-06T18:34:04|2026-12-06T18:34:21|00:00:17|COMPLETED|0:0
30277471|2026-12-06T18:33:24|2026-12-06T18:33:30|2026-12-06T19:30:40|00:57:10|COMPLETED|0:0
30277471.batch|2026-12-06T18:33:30|2026-12-06T18:33:30|2026-12-06T19:30:40|00:57:10|COMPLETED|0:0
30277471.extern|2026-12-06T18:33:30|2026-12-06T18:33:30|2026-12-06T19:30:40|00:57:10|COMPLETED|0:0
30277471.0|2026-12-06T18:35:39|2026-12-06T18:35:39|2026-12-06T18:35:39|00:00:00|COMPLETED|0:0
30277497|2026-12-06T18:33:51|2026-12-06T19:30:48|2026-12-06T19:31:00|00:00:12|COMPLETED|0:0
30277497.batch|2026-12-06T19:30:48|2026-12-06T19:30:48|2026-12-06T19:31:00|00:00:12|COMPLETED|0:0
30277497.extern|2026-12-06T19:30:48|2026-12-06T19:30:48|2026-12-06T19:31:00|00:00:12|COMPLETED|0:0

```

## Observed dataset

| split | samples | negative | positive | dtype | sampled invalid tiles |
| --- | --- | --- | --- | --- | --- |
| train | 262144 | 131072 | 131072 | uint8 | 0 |
| valid | 32768 | 16399 | 16369 | uint8 | 0 |
| test | 32768 | 16391 | 16377 | uint8 | 0 |

The full label counts are exact; corruption/overlap checks sample images. Original balanced PCAM is installed, not the verified poisoned course release.

## Three-seed validation results

| seed | AP | PR-AUC | F2 | validation loss |
| --- | --- | --- | --- | --- |
| 42 | 0.756554 | 0.756483 | 0.864462 | 0.574573 |
| 43 | 0.764605 | 0.764533 | 0.866267 | 0.584806 |
| 44 | 0.756554 | 0.756484 | 0.86462 | 0.579009 |

Mean and sample standard deviation:

| statistic | AP | PR-AUC | F2 | validation loss |
| --- | --- | --- | --- | --- |
| mean | 0.759238 | 0.759166 | 0.865116 | 0.579463 |
| std | 0.00464799 | 0.00464759 | 0.000999541 | 0.0051315 |

## Identical-configuration repeat

```json
{
  "same_effective_configuration": true,
  "metrics.csv": {
    "identical": true,
    "maximum_absolute_difference": 0.0
  },
  "steps.csv": {
    "identical": true,
    "maximum_absolute_difference": 0.0
  }
}
```

These two runs use scur0961; group-member login repeats remain outstanding.

## Per-step gradient norms

| run | minimum | median | maximum |
| --- | --- | --- | --- |
| seed-42-30277471-20261206T173351.024772Z | 0.489395 | 1.3788 | 5.60353 |
| seed-43-30277471-20261206T173833.210543Z | 0.498632 | 1.45225 | 5.37429 |
| seed-44-30277471-20261206T174310.199515Z | 0.41026 | 1.54602 | 5.62829 |

![Gradient norms and LR](evidence/three_seeds/learning_curves.png)

## Champion selected on validation

Run: `experiments/results/assignment_runs/grid-3-30277471-20261206T180641.821068Z`.

```yaml
benchmark:
  batch_sizes:
  - 8
  - 16
  - 32
  - 128
  - 256
  - 512
  big_hidden_units:
  - 512
  - 256
  - 128
  iterations: 100
data:
  batch_size: 32
  data_path: /dev/shm/pcam-scur0961-30277471
  dataset_type: pcam
  dataset_version: original-pcam-zenodo-2546921
  filter_train: false
  input_shape:
  - 3
  - 96
  - 96
  num_workers: 2
  source_data_path: ./data/pcam
experiment_name: grid-3-30277471
model:
  dropout_rate: 0.2
  hidden_units:
  - 64
  - 32
  num_classes: 2
seed: 42
training:
  deterministic: true
  device: cuda
  epochs: 3
  fbeta_beta: 2.0
  learning_rate: 0.01
  lr_gamma: 0.5
  lr_step_size: 2
  momentum: 0.0
  optimiser: sgd
  save_dir: experiments/results/assignment_runs
  weight_decay: 0.0

```

| run | seed | batch_size | learning_rate | first_hidden_width | val_average_precision | val_fbeta | val_loss |
| --- | --- | --- | --- | --- | --- | --- | --- |
| grid-3-30277471-20261206T180641.821068Z | 42 | 32 | 0.01 | 64 | 0.76949 | 0.866162 | 0.583565 |
| grid-7-30277471-20261206T182514.092300Z | 42 | 128 | 0.01 | 64 | 0.756554 | 0.864462 | 0.574573 |
| grid-6-30277471-20261206T182035.981756Z | 42 | 128 | 0.01 | 32 | 0.753502 | 0.863781 | 0.594356 |
| grid-0-30277471-20261206T175227.108948Z | 42 | 32 | 0.001 | 32 | 0.751752 | 0.863387 | 0.579021 |
| grid-1-30277471-20261206T175712.096441Z | 42 | 32 | 0.001 | 64 | 0.751052 | 0.862625 | 0.57921 |
| grid-2-30277471-20261206T180154.121139Z | 42 | 32 | 0.01 | 32 | 0.743836 | 0.859447 | 0.594386 |
| grid-5-30277471-20261206T181600.859215Z | 42 | 128 | 0.001 | 64 | 0.743111 | 0.865197 | 0.59381 |
| grid-4-30277471-20261206T181124.158174Z | 42 | 128 | 0.001 | 32 | 0.737663 | 0.865316 | 0.599081 |

![Hyperparameter correlations](evidence/search/sweep_correlation.png)

## Test evaluation at the validation-selected threshold

```json
{
  "split": "test",
  "samples": 32768,
  "loss": 0.6499383423069958,
  "average_precision": 0.7214387482404574,
  "pr_auc": 0.7213414087424967,
  "accuracy": 0.60833740234375,
  "majority_baseline_accuracy": 0.500213623046875,
  "majority_baseline_average_precision": 0.499786376953125,
  "validation_threshold": 0.23904381692409515,
  "confusion_matrix": [
    [
      4879,
      11512
    ],
    [
      1322,
      15055
    ]
  ],
  "classification_report": {
    "0": {
      "precision": 0.7868085792614095,
      "recall": 0.29766335183942405,
      "f1-score": 0.4319228045325779,
      "support": 16391.0
    },
    "1": {
      "precision": 0.5666804682500847,
      "recall": 0.9192770348659706,
      "f1-score": 0.7011456780923994,
      "support": 16377.0
    },
    "accuracy": 0.60833740234375,
    "macro avg": {
      "precision": 0.676744523755747,
      "recall": 0.6084701933526973,
      "f1-score": 0.5665342413124886,
      "support": 32768.0
    },
    "weighted avg": {
      "precision": 0.676791548193524,
      "recall": 0.60833740234375,
      "f1-score": 0.5664767291019503,
      "support": 32768.0
    }
  },
  "fbeta": 0.8175400488732012,
  "default_threshold_classification_report": {
    "0": {
      "precision": 0.5949232343909928,
      "recall": 0.8865230919406991,
      "f1-score": 0.7120246961975696,
      "support": 16391.0
    },
    "1": {
      "precision": 0.7770586120100683,
      "recall": 0.39586004762777066,
      "f1-score": 0.5245145631067961,
      "support": 16377.0
    },
    "accuracy": 0.64129638671875,
    "macro avg": {
      "precision": 0.6859909232005306,
      "recall": 0.6411915697842349,
      "f1-score": 0.6182696296521828,
      "support": 32768.0
    },
    "weighted avg": {
      "precision": 0.6859520148862199,
      "recall": 0.64129638671875,
      "f1-score": 0.6183096861381336,
      "support": 32768.0
    }
  },
  "default_threshold_fbeta": 0.4389243205914612,
  "all_positive_baseline_fbeta": 0.8332146200496561,
  "majority_baseline_fbeta": 0.0,
  "brightness_slices": {
    "dark": {
      "samples": 24,
      "positives": 0,
      "fbeta": 0.0
    },
    "bright": {
      "samples": 7750,
      "positives": 1497,
      "fbeta": 0.5958132045088567
    },
    "middle": {
      "samples": 24994,
      "positives": 14880,
      "fbeta": 0.8445876006186295
    }
  }
}
```

F2 improvement over the measured training-majority baseline: 0.817540; accuracy difference: 0.108124. Threshold 0.239044; test F2 at 0.5 is 0.438924.

![PR and confusion matrix](evidence/champion_test_metrics.png)

![False positives and negatives](evidence/champion_test_errors.png)

At the validation-selected threshold, test precision is 0.566680 and recall 0.919277. At threshold 0.5, precision is 0.777059 and recall 0.395860. The precision difference is -0.210378 and recall difference +0.523417. For context, always predicting positive gives test F2 0.833215.

## Measured forward-only throughput

| device | model | batch_size | parameters | images_per_second | peak_cuda_allocated_bytes | slurm_job_id | hostname |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cuda | big | 128 | 14320770 | 383324 | 1.0696e+08 | 30277475 | gcn114.local.snellius.surf.nl |
| cuda | big | 16 | 14320770 | 101745 | 9.37052e+07 | 30277429 | gcn114.local.snellius.surf.nl |
| cuda | big | 256 | 14320770 | 635061 | 1.22033e+08 | 30277476 | gcn138.local.snellius.surf.nl |
| cuda | big | 32 | 14320770 | 208309 | 9.55238e+07 | 30277430 | gcn142.local.snellius.surf.nl |
| cuda | big | 512 | 14320770 | 955071 | 1.50083e+08 | 30277041 | gcn114.local.snellius.surf.nl |
| cuda | big | 8 | 14320770 | 54379.2 | 9.27959e+07 | 30277398 | gcn142.local.snellius.surf.nl |
| cpu | baseline | 1 | 1771682 | 4181.48 | n/a | 30276909 | tcn4.local.snellius.surf.nl |
| cuda | baseline | 1 | 1771682 | 12892.1 | 4.18028e+07 | 30277040 | gcn152.local.snellius.surf.nl |
| cuda | baseline | 128 | 1771682 | 1.25297e+06 | 5.64204e+07 | 30277363 | gcn114.local.snellius.surf.nl |
| cuda | baseline | 16 | 1771682 | 205395 | 4.34668e+07 | 30277341 | gcn114.local.snellius.surf.nl |
| cuda | baseline | 256 | 1771682 | 1.96582e+06 | 7.11496e+07 | 30277364 | gcn142.local.snellius.surf.nl |
| cuda | baseline | 32 | 1771682 | 314072 | 4.52424e+07 | 30277342 | gcn152.local.snellius.surf.nl |
| cuda | baseline | 512 | 1771682 | 3.54445e+06 | 9.85108e+07 | 30277397 | gcn114.local.snellius.surf.nl |
| cuda | baseline | 8 | 1771682 | 101372 | 4.25789e+07 | 30277293 | gcn152.local.snellius.surf.nl |

## Remaining external evidence

- Confirmed poisoned course dataset, if required for assessment.
- Group member identities and same-config runs from their accounts.
- Genuine team PR reviews and hosted CI pass.
- Publishing the final README/checkpoint/report to the selected group repository.
