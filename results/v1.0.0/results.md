# Results

# Evaluation
## mindgrab-s1.0
### global (5 subjects)
| metric | mean | median | std |
| :--- | :--- | :--- | :--- |
| dice | 0.4 | 0.46 | 0.13 |
| hd95 [mm] | 31.53 | 29.39 | 4.79 |
| volume_error [%] | 355.99 | 231.93 | 214.72 |

### mulatta (3 subjects)
| metric | mean | median | std |
| :--- | :--- | :--- | :--- |
| dice | 0.49 | 0.5 | 0.03 |
| hd95 [mm] | 28.21 | 27.94 | 1.06 |
| volume_error [%] | 206.51 | 201.43 | 23.29 |

### fascicularis (2 subjects)
| metric | mean | median | std |
| :--- | :--- | :--- | :--- |
| dice | 0.26 | 0.26 | 0.04 |
| hd95 [mm] | 36.49 | 36.49 | 2.71 |
| volume_error [%] | 580.21 | 580.21 | 125.53 |

## mindgrab-s2.6
### global (5 subjects)
| metric | mean | median | std |
| :--- | :--- | :--- | :--- |
| dice | 0.94 | 0.94 | 0.01 |
| hd95 [mm] | 6.73 | 4.06 | 4.56 |
| volume_error [%] | 4.98 | 3.86 | 3.41 |

### fascicularis (2 subjects)
| metric | mean | median | std |
| :--- | :--- | :--- | :--- |
| dice | 0.94 | 0.94 | 0.0 |
| hd95 [mm] | 3.15 | 3.15 | 1.29 |
| volume_error [%] | 4.52 | 4.52 | 4.23 |

### mulatta (3 subjects)
| metric | mean | median | std |
| :--- | :--- | :--- | :--- |
| dice | 0.93 | 0.93 | 0.01 |
| hd95 [mm] | 9.11 | 11.41 | 4.4 |
| volume_error [%] | 5.28 | 3.86 | 3.74 |

## finetuned-s2.6
### global (5 subjects)
| metric | mean | median | std |
| :--- | :--- | :--- | :--- |
| dice | 0.93 | 0.93 | 0.01 |
| hd95 [mm] | 10.02 | 11.8 | 5.49 |
| volume_error [%] | 3.78 | 3.18 | 3.14 |

### fascicularis (2 subjects)
| metric | mean | median | std |
| :--- | :--- | :--- | :--- |
| dice | 0.93 | 0.93 | 0.01 |
| hd95 [mm] | 7.25 | 7.25 | 6.44 |
| volume_error [%] | 6.76 | 6.76 | 2.53 |

### mulatta (3 subjects)
| metric | mean | median | std |
| :--- | :--- | :--- | :--- |
| dice | 0.93 | 0.92 | 0.02 |
| hd95 [mm] | 11.87 | 12.63 | 5.17 |
| volume_error [%] | 1.8 | 1.74 | 1.34 |

# Interpretation
## Rescaling
Rescaling the voxel sizes alone, with no retraining, takes MindGrab from failure to near-ceiling macaque brain extraction: mean Dice rises from 0.40 to 0.94, HD95 drops from 31.5 mm to 6.7 mm, and volume error falls from 356 % to 5 %. The gain holds for both species (Dice 0.49 → 0.93 for *mulatta*, 0.26 → 0.94 for *fascicularis*).

## Fine-tuning
Fine-tuning on PRIME-DE does not improve on the rescaled baseline overall. It lowers the mean volume error (3.8 % vs 5.0 %), mainly on *mulatta* (1.8 % vs 5.3 %), which is logical because the train dataset is composed of 27 mulatta and only 11 fascicularis. The Dice is practically unchanged (0.93 vs 0.94) and the HD95 is higher (10.0 mm vs 6.7 mm), suggesting a few stray voxels far from the brain rather than a global shift of the mask.

## Mindgrab-s2.6 vs Finetuned-s2.6
We only have 5 subjects (3 *mulatta*, 2 *fascicularis*), and the standard deviations are about as large as the differences between the two models.
We cannot say these differences are real and would need more subjects to be sure.
