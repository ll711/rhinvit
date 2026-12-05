### hparam_search
| setting | val_AP (mean ± sd, 3 seeds) | seeds | best_epochs |
|---|---|---|---|
| augreg_in21k_ft_in1k_1e-05_0001 | 0.6540 ± 0.0125 | 3 | [55, 39, 59] |
| augreg_in21k_ft_in1k_1e-05_0005 | 0.6514 ± 0.0144 | 3 | [71, 53, 32] |
| augreg_in21k_ft_in1k_5e-05_0001 | 0.6901 ± 0.0157 | 3 | [73, 63, 51] |
| augreg_in21k_ft_in1k_5e-05_0005 | 0.6887 ± 0.0263 | 3 | [32, 92, 75] |
| dino_0.0001_0.0005 | 0.7146 ± 0.0304 | 3 | [81, 20, 76] |
| dino_0.0001_0.001 | 0.7141 ± 0.0103 | 3 | [51, 67, 44] |
| dino_1e-05_0001 | 0.6847 ± 0.0111 | 3 | [17, 26, 28] |
| dino_1e-05_0005 | 0.6969 ± 0.0033 | 3 | [98, 26, 50] |
| dino_5e-05_0.001 | 0.7274 ± 0.0141 | 3 | [46, 28, 56] |
| dino_5e-05_0001 | 0.7073 ± 0.0055 | 3 | [34, 26, 31] |
| dino_5e-05_0005 | 0.7342 ± 0.0171 | 3 | [86, 42, 62] |

### alpha_c_search
| setting | val_AP (mean ± sd, 3 seeds) | seeds | best_epochs |
|---|---|---|---|
| alpha0.1 | 0.7362 ± 0.0099 | 3 | [53, 38, 57] |
| alpha0.5 | 0.7291 ± 0.0082 | 3 | [41, 42, 41] |
| alpha1.0 | 0.7406 ± 0.0110 | 3 | [48, 47, 79] |

### Ablation (mean ± sd over seeds 42/123/2026)
| model | val AP | val AP50 | val AP75 | test AP | test AP50 | test AP75 | test AR | α at best ckpt (per seed) | best epoch | train time / run (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| A  2D PE (baseline) | 0.7236 ± 0.0106 | 1.0000 ± 0.0000 | 0.8532 ± 0.0558 | 0.6768 ± 0.0122 | 0.9521 ± 0.0293 | 0.7479 ± 0.0200 | 0.7246 ± 0.0030 | - | [53, 66, 77] | 171 |
| B  depth-only PE | 0.4594 ± 0.0403 | 0.8669 ± 0.0487 | 0.3653 ± 0.1415 | 0.3574 ± 0.0214 | 0.7743 ± 0.0288 | 0.2837 ± 0.0584 | 0.4175 ± 0.0213 | - | [65, 33, 17] | 55 |
| C  2D + fixed-α depth | 0.7423 ± 0.0300 | 1.0000 ± 0.0000 | 0.8627 ± 0.0199 | 0.6678 ± 0.0013 | 0.9574 ± 0.0026 | 0.7477 ± 0.0327 | 0.7187 ± 0.0027 | 1.0 (fixed) | [80, 47, 66] | 80 |
| D  RhinoViT (learnable α) | 0.7083 ± 0.0405 | 0.9863 ± 0.0237 | 0.8290 ± 0.0479 | 0.6466 ± 0.0407 | 0.9270 ± 0.0125 | 0.7635 ± 0.0213 | 0.7018 ± 0.0365 | [0.0423, 0.0336, -0.0413] | [75, 57, 17] | 65 |
| D-ctrl constant depth | 0.7292 ± 0.0126 | 1.0000 ± 0.0000 | 0.8473 ± 0.0598 | 0.6590 ± 0.0209 | 0.9282 ± 0.0291 | 0.7251 ± 0.0137 | 0.7170 ± 0.0141 | [-0.0012, -0.0009, -0.0002] | [69, 82, 42] | 78 |
| D-ctrl shuffled depth | 0.7160 ± 0.0129 | 1.0000 ± 0.0000 | 0.8031 ± 0.0631 | 0.6496 ± 0.0296 | 0.9271 ± 0.0264 | 0.7548 ± 0.0118 | 0.7041 ± 0.0266 | [-0.0013, -0.0037, 0.0008] | [41, 43, 75] | 68 |

### Paired per-seed differences vs Model A (test)
| model | metric | per-seed diff vs A | mean diff | seeds better than A |
|---|---|---|---|---|
| B  depth-only PE | AP | [-0.3027, -0.3452, -0.3104] | -0.3194 | 0/3 |
| B  depth-only PE | AP50 | [-0.188, -0.217, -0.1284] | -0.1778 | 0/3 |
| B  depth-only PE | AP75 | [-0.3974, -0.5489, -0.4462] | -0.4642 | 0/3 |
| B  depth-only PE | AR | [-0.2807, -0.3228, -0.3175] | -0.307 | 0/3 |
| C  2D + fixed-α depth | AP | [-0.0142, -0.0173, 0.0046] | -0.009 | 1/3 |
| C  2D + fixed-α depth | AP50 | [-0.023, 0.002, 0.037] | 0.0053 | 2/3 |
| C  2D + fixed-α depth | AP75 | [0.0584, -0.0385, -0.0204] | -0.0002 | 1/3 |
| C  2D + fixed-α depth | AR | [-0.0018, -0.0123, -0.0035] | -0.0058 | 0/3 |
| D  RhinoViT (learnable α) | AP | [-0.016, -0.0114, -0.063] | -0.0301 | 0/3 |
| D  RhinoViT (learnable α) | AP50 | [-0.0368, -0.0357, -0.003] | -0.0252 | 0/3 |
| D  RhinoViT (learnable α) | AP75 | [0.0355, 0.0183, -0.0071] | 0.0156 | 2/3 |
| D  RhinoViT (learnable α) | AR | [0.0, -0.0053, -0.0632] | -0.0228 | 0/3 |
| D-ctrl constant depth | AP | [-0.0245, -0.0042, -0.0246] | -0.0178 | 0/3 |
| D-ctrl constant depth | AP50 | [-0.0343, -0.0117, -0.0258] | -0.0239 | 0/3 |
| D-ctrl constant depth | AP75 | [0.0032, -0.0315, -0.0401] | -0.0228 | 1/3 |
| D-ctrl constant depth | AR | [-0.007, 0.0035, -0.0193] | -0.0076 | 1/3 |
| D-ctrl shuffled depth | AP | [-0.0664, -0.0275, 0.0123] | -0.0272 | 1/3 |
| D-ctrl shuffled depth | AP50 | [-0.0814, -0.016, 0.0222] | -0.025 | 1/3 |
| D-ctrl shuffled depth | AP75 | [0.0158, -0.0119, 0.0168] | 0.0069 | 2/3 |
| D-ctrl shuffled depth | AR | [-0.0491, -0.0123, 0.0] | -0.0205 | 0/3 |

### Instance-level bootstrap of mean OKS difference vs A (test, 5000 resamples)
| model | mean OKS diff vs A | 95% bootstrap CI | instances | instances better / worse |
|---|---|---|---|---|
| B  depth-only PE | -0.172 | [-0.2100, -0.1370] | 57 | 5 / 52 |
| C  2D + fixed-α depth | -0.0015 | [-0.0134, 0.0101] | 57 | 29 / 28 |
| D  RhinoViT (learnable α) | -0.0082 | [-0.0151, -0.0011] | 57 | 19 / 38 |
| D-ctrl constant depth | -0.0023 | [-0.0090, 0.0056] | 57 | 27 / 30 |
| D-ctrl shuffled depth | -0.0067 | [-0.0140, -0.0001] | 57 | 23 / 34 |

### keypoint_group_errors.csv
| model | norm_err | pck@0.1 | group |
|---|---|---|---|
| baseline | 0.0279 | 0.969 | head |
| ctrl_const_depth | 0.0279 | 0.969 | head |
| ctrl_shuffle_depth | 0.026 | 0.9746 | head |
| depth_only | 0.1015 | 0.8709 | head |
| fixed_depth | 0.0267 | 0.9703 | head |
| rhinovit | 0.027 | 0.9746 | head |
| baseline | 0.0507 | 0.9558 | neck_tail |
| ctrl_const_depth | 0.0502 | 0.9548 | neck_tail |
| ctrl_shuffle_depth | 0.0518 | 0.9691 | neck_tail |
| depth_only | 0.1327 | 0.8065 | neck_tail |
| fixed_depth | 0.052 | 0.9527 | neck_tail |
| rhinovit | 0.0522 | 0.9558 | neck_tail |
| baseline | 0.0734 | 0.8401 | front_limbs |
| ctrl_const_depth | 0.0746 | 0.8424 | front_limbs |
| ctrl_shuffle_depth | 0.0752 | 0.8484 | front_limbs |
| depth_only | 0.1748 | 0.6122 | front_limbs |
| fixed_depth | 0.0711 | 0.8525 | front_limbs |
| rhinovit | 0.0763 | 0.8403 | front_limbs |
| baseline | 0.0671 | 0.8786 | hind_limbs |
| ctrl_const_depth | 0.0683 | 0.8799 | hind_limbs |
| ctrl_shuffle_depth | 0.0737 | 0.8646 | hind_limbs |
| depth_only | 0.1693 | 0.678 | hind_limbs |
| fixed_depth | 0.0728 | 0.876 | hind_limbs |
| rhinovit | 0.0739 | 0.8604 | hind_limbs |

### subgroup_oks.csv
| model | bin | mean | count | group |
|---|---|---|---|---|
| baseline | <=10 | 0.7359 | 54 | visible_kpts |
| baseline | 11-13 | 0.8574 | 27 | visible_kpts |
| baseline | 14-17 | 0.8849 | 90 | visible_kpts |
| ctrl_const_depth | <=10 | 0.7296 | 54 | visible_kpts |
| ctrl_const_depth | 11-13 | 0.8492 | 27 | visible_kpts |
| ctrl_const_depth | 14-17 | 0.8868 | 90 | visible_kpts |
| ctrl_shuffle_depth | <=10 | 0.7257 | 54 | visible_kpts |
| ctrl_shuffle_depth | 11-13 | 0.8539 | 27 | visible_kpts |
| ctrl_shuffle_depth | 14-17 | 0.8793 | 90 | visible_kpts |
| depth_only | <=10 | 0.5445 | 54 | visible_kpts |
| depth_only | 11-13 | 0.7147 | 27 | visible_kpts |
| depth_only | 14-17 | 0.7158 | 90 | visible_kpts |
| fixed_depth | <=10 | 0.7334 | 54 | visible_kpts |
| fixed_depth | 11-13 | 0.8605 | 27 | visible_kpts |
| fixed_depth | 14-17 | 0.8827 | 90 | visible_kpts |
| rhinovit | <=10 | 0.7344 | 54 | visible_kpts |
| rhinovit | 11-13 | 0.8465 | 27 | visible_kpts |
| rhinovit | 14-17 | 0.8735 | 90 | visible_kpts |
| baseline | small_tercile | 0.8669 | 57 | size |
| baseline | mid_tercile | 0.825 | 57 | size |
| baseline | large_tercile | 0.8087 | 57 | size |
| ctrl_const_depth | small_tercile | 0.8745 | 57 | size |
| ctrl_const_depth | mid_tercile | 0.8163 | 57 | size |
| ctrl_const_depth | large_tercile | 0.8028 | 57 | size |
| ctrl_shuffle_depth | small_tercile | 0.8626 | 57 | size |
| ctrl_shuffle_depth | mid_tercile | 0.8205 | 57 | size |
| ctrl_shuffle_depth | large_tercile | 0.7973 | 57 | size |
| depth_only | small_tercile | 0.7049 | 57 | size |
| depth_only | mid_tercile | 0.6118 | 57 | size |
| depth_only | large_tercile | 0.6679 | 57 | size |
| fixed_depth | small_tercile | 0.8666 | 57 | size |
| fixed_depth | mid_tercile | 0.8311 | 57 | size |
| fixed_depth | large_tercile | 0.7984 | 57 | size |
| rhinovit | small_tercile | 0.8611 | 57 | size |
| rhinovit | mid_tercile | 0.8167 | 57 | size |
| rhinovit | large_tercile | 0.7981 | 57 | size |

### Per-keypoint PCK@0.1 (test, mean over seeds)
| keypoint | baseline | depth_only | fixed_depth | rhinovit | ctrl_const_depth | ctrl_shuffle_depth |
|---|---|---|---|---|---|---|
| left_eye | 0.957 | 0.899 | 0.957 | 0.957 | 0.957 | 0.957 |
| right_eye | 0.99 | 0.917 | 1.0 | 1.0 | 0.99 | 1.0 |
| nose | 0.961 | 0.797 | 0.954 | 0.967 | 0.961 | 0.967 |
| neck | 0.92 | 0.759 | 0.914 | 0.92 | 0.926 | 0.938 |
| root_of_tail | 0.992 | 0.854 | 0.992 | 0.992 | 0.984 | 1.0 |
| left_shoulder | 0.879 | 0.645 | 0.872 | 0.865 | 0.858 | 0.879 |
| left_elbow | 0.804 | 0.514 | 0.783 | 0.812 | 0.797 | 0.804 |
| left_front_paw | 0.692 | 0.419 | 0.735 | 0.684 | 0.709 | 0.718 |
| right_shoulder | 0.936 | 0.851 | 0.95 | 0.943 | 0.943 | 0.943 |
| right_elbow | 0.858 | 0.723 | 0.929 | 0.901 | 0.901 | 0.908 |
| right_front_paw | 0.87 | 0.52 | 0.846 | 0.837 | 0.846 | 0.837 |
| left_hip | 0.919 | 0.778 | 0.889 | 0.909 | 0.919 | 0.889 |
| left_knee | 0.889 | 0.709 | 0.897 | 0.88 | 0.889 | 0.889 |
| left_back_paw | 0.778 | 0.481 | 0.75 | 0.713 | 0.759 | 0.741 |
| right_hip | 0.958 | 0.817 | 0.967 | 0.925 | 0.95 | 0.925 |
| right_knee | 0.88 | 0.769 | 0.906 | 0.897 | 0.906 | 0.897 |
| right_back_paw | 0.847 | 0.514 | 0.847 | 0.838 | 0.856 | 0.847 |

### Per-keypoint mean error / sqrt(area) (test)
| keypoint | baseline | depth_only | fixed_depth | rhinovit | ctrl_const_depth | ctrl_shuffle_depth |
|---|---|---|---|---|---|---|
| left_eye | 0.0286 | 0.0761 | 0.0313 | 0.0313 | 0.0293 | 0.029 |
| right_eye | 0.025 | 0.0736 | 0.0176 | 0.0186 | 0.0248 | 0.02 |
| nose | 0.0301 | 0.1547 | 0.0312 | 0.0309 | 0.0295 | 0.0291 |
| neck | 0.0563 | 0.1321 | 0.0589 | 0.0578 | 0.0555 | 0.0567 |
| root_of_tail | 0.0452 | 0.1333 | 0.0451 | 0.0467 | 0.0449 | 0.0468 |
| left_shoulder | 0.0696 | 0.1409 | 0.0632 | 0.0695 | 0.0738 | 0.0692 |
| left_elbow | 0.0805 | 0.2108 | 0.0873 | 0.086 | 0.0875 | 0.089 |
| left_front_paw | 0.109 | 0.2403 | 0.0986 | 0.1131 | 0.1012 | 0.1076 |
| right_shoulder | 0.0485 | 0.098 | 0.0523 | 0.0524 | 0.0541 | 0.0523 |
| right_elbow | 0.0669 | 0.1313 | 0.0518 | 0.0568 | 0.0592 | 0.0559 |
| right_front_paw | 0.0657 | 0.2276 | 0.0737 | 0.0801 | 0.0717 | 0.0771 |
| left_hip | 0.0551 | 0.107 | 0.0584 | 0.0593 | 0.0577 | 0.0583 |
| left_knee | 0.0667 | 0.15 | 0.065 | 0.0695 | 0.0677 | 0.0724 |
| left_back_paw | 0.0826 | 0.2501 | 0.0864 | 0.0978 | 0.0823 | 0.0818 |
| right_hip | 0.0588 | 0.1288 | 0.0693 | 0.0699 | 0.0639 | 0.076 |
| right_knee | 0.0656 | 0.1347 | 0.0693 | 0.0704 | 0.0653 | 0.0746 |
| right_back_paw | 0.0742 | 0.2451 | 0.0881 | 0.0768 | 0.0728 | 0.079 |

### Benchmark
GPU: NVIDIA GeForce RTX 5080 Laptop GPU
```json
{
 "params": {
  "A_total": 24292497,
  "D_total": 24342290,
  "vit_backbone": 21665664,
  "depth_encoder": 49792,
  "alpha": 1,
  "keypoint_head": 2626833,
  "A_trainable": 24292497,
  "D_trainable": 24342290,
  "depth_estimator_frozen": 24785089
 },
 "flops": {
  "A_pose_model": {
   "GFLOPs": 11.485022208,
   "GMACs": 5.742511104
  },
  "D_pose_model": {
   "GFLOPs": 11.504339968,
   "GMACs": 5.752169984
  },
  "D_depth_encoder_only": {
   "GFLOPs": 0.01931776,
   "GMACs": 0.00965888
  },
  "D_keypoint_head_only": {
   "GFLOPs": 2.2880256,
   "GMACs": 1.1440128
  },
  "depth_estimator_DA2S": {
   "GFLOPs": 201.23885568,
   "GMACs": 100.61942784
  }
 },
 "end_to_end": {
  "A_no_depth": {
   "mean_ms": 4.352151984940065,
   "median_ms": 4.3417619990577805,
   "p95_ms": 4.7879590510092385,
   "std_ms": 0.334971164156419,
   "fps": 229.77138745621528,
   "n": 200,
   "peak_gpu_mem_MB": 301.9228515625
  },
  "D_precomputed_depth_cache": {
   "mean_ms": 17.347883024967814,
   "median_ms": 16.87529450009606,
   "p95_ms": 20.07969660062372,
   "std_ms": 1.2758828068134351,
   "fps": 57.643921080212344,
   "n": 200,
   "peak_gpu_mem_MB": 302.2099609375
  },
  "D_live_depth_estimation": {
   "mean_ms": 27.28757853006755,
   "median_ms": 27.002933499716164,
   "p95_ms": 29.676906599706854,
   "std_ms": 1.2968074918045178,
   "fps": 36.64671084310846,
   "n": 100,
   "peak_gpu_mem_MB": 378.5146484375
  }
 },
 "model_only": {
  "A_fp32": {
   "mean_ms": 2.8380650200051605,
   "median_ms": 2.817561498886789,
   "p95_ms": 2.9369584995038163,
   "std_ms": 0.08579896281098226,
   "fps": 352.3527448987697,
   "n": 200,
   "peak_gpu_mem_MB": 259.806640625
  },
  "A_bf16": {
   "mean_ms": 3.3784045400716423,
   "median_ms": 3.279505499449442,
   "p95_ms": 4.258397150806559,
   "std_ms": 0.424217862529089,
   "fps": 295.9977078348332,
   "n": 200,
   "peak_gpu_mem_MB": 301.3486328125
  },
  "D_fp32": {
   "mean_ms": 3.015988360011761,
   "median_ms": 2.979799000058847,
   "p95_ms": 3.1816331508707663,
   "std_ms": 0.14812621855118424,
   "fps": 331.5662663884089,
   "n": 200,
   "peak_gpu_mem_MB": 259.806640625
  },
  "D_bf16": {
   "mean_ms": 3.306001114915489,
   "median_ms": 3.266624500611215,
   "p95_ms": 3.557553501104848,
   "std_ms": 0.3125220412093506,
   "fps": 302.4802367695399,
   "n": 200,
   "peak_gpu_mem_MB": 301.4443359375
  }
 },
 "stage_latency": {
  "1_rgb_preprocess_cpu": {
   "mean_ms": 0.9587376448507712,
   "median_ms": 0.9142539993263199,
   "p95_ms": 1.0589690995402634,
   "std_ms": 0.0852164381551263,
   "fps": 1043.0382131867277,
   "n": 200
  },
  "2_depth_estimation_DA2S_fp16": {
   "mean_ms": 20.159084259885276,
   "median_ms": 20.033466500535724,
   "p95_ms": 21.35838964914001,
   "std_ms": 0.8867506962364873,
   "fps": 49.60542786112106,
   "n": 100
  },
  "2b_depth_crop_normalise_cpu": {
   "mean_ms": 1.8007802700412867,
   "median_ms": 1.7973109997910797,
   "p95_ms": 1.901721049216576,
   "std_ms": 0.05965116762548959,
   "fps": 555.314835816739,
   "n": 200
  },
  "2c_depth_cache_load_fp16_npy": {
   "mean_ms": 9.176768479928796,
   "median_ms": 9.113101999901119,
   "p95_ms": 9.851071951288759,
   "std_ms": 0.34695211258104164,
   "fps": 108.97082150292617,
   "n": 200
  },
  "3_depth_patch_encoding": {
   "mean_ms": 0.11228831506741699,
   "median_ms": 0.10192500030825613,
   "p95_ms": 0.17747084966686083,
   "std_ms": 0.03340348061898056,
   "fps": 8905.646143141503,
   "n": 200
  },
  "4_vit_forward_A_bf16": {
   "mean_ms": 2.9384588149787305,
   "median_ms": 2.884669000195572,
   "p95_ms": 3.3383550993676177,
   "std_ms": 0.2458290486813795,
   "fps": 340.3144515425983,
   "n": 200
  },
  "4_vit_forward_D_bf16_incl_HDPE": {
   "mean_ms": 3.228559029957978,
   "median_ms": 3.2339390008928603,
   "p95_ms": 3.609386651169188,
   "std_ms": 0.26062626063476607,
   "fps": 309.7357027456969,
   "n": 200
  },
  "5_keypoint_decoder_bf16": {
   "mean_ms": 0.28226542999618687,
   "median_ms": 0.2524049996281974,
   "p95_ms": 0.375562201043067,
   "std_ms": 0.22600024780254263,
   "fps": 3542.7646949663977,
   "n": 200
  },
  "6_postprocess_decode_cpu": {
   "mean_ms": 0.1269822400809062,
   "median_ms": 0.11530200026754756,
   "p95_ms": 0.17499799978395458,
   "std_ms": 0.024495391477535045,
   "fps": 7875.117019221383,
   "n": 200
  }
 },
 "storage": {
  "checkpoint_MB_each": 92.7293586730957,
  "checkpoints_total_MB": 1671.9965171813965,
  "depth_cache_MB": 252.6906032562256
 },
 "depth_estimator_input_hw": [
  518,
  784
 ],
 "example_image_hw": [
  678,
  1024
 ]
}
```