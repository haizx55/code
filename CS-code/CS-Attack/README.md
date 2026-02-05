# CS-Attack Implementation

## Abstract

CS-Attack is a gradient-based adversarial example generation method that generates adversarial examples by computing gradients and applying greedy perturbations. This implementation includes both targeted and untargeted attack versions, with perturbation constraints to control the number of modified pixels.

## Directory Structure

```
CS-Attack/
├── target attack/            # Targeted attack implementation
│   └── CS-Attack.py          # CS-Attack targeted attack implementation
└── untarget attack/          # Untargeted attack implementation
    └── CS-Attack.py          # CS-Attack untargeted attack implementation
```

## Implementation Principle

The core idea of CS-Attack is to generate adversarial examples by computing gradients and applying greedy perturbations, with the following steps:

1. **Gradient Computation**: Compute the model's gradients with respect to the input image to understand which pixels' modifications will have the greatest impact on the model's prediction
2. **Gradient Mask Generation**: Generate a mask based on gradient magnitudes, retaining only pixels with larger gradients for modification
3. **Greedy Perturbation**: Apply perturbations to pixels in the mask, maximizing the target class score and minimizing the original class score for targeted attacks, or minimizing the original class score and maximizing the second-best class score for untargeted attacks
4. **Iterative Optimization**: Repeat the above steps until the attack objective is achieved or the maximum number of iterations is reached

## Usage

### Targeted Attack

1. **Configure Parameters**:
   - `actual_images_folder_absolute_path`: Absolute path to the folder containing original images
   - `output_directory`: Path to save adversarial samples
   - `index_file_absolute_path`: Path to class index file
   - `weight_file_absolute_path`: Path to model weights file
   - `degree`: Perturbation degree (default: 255)
   - `iteration_step_size`: Step size per iteration (default: 0.017)

2. **Run Attack**:
   ```python
   # Configure parameters in CS-Attack.py and run
   python "CS-Attack/target attack/CS-Attack.py"
   ```

### Untargeted Attack

1. **Configure Parameters**:
   - Same as targeted attack, but with different attack objectives

2. **Run Attack**:
   ```python
   # Configure parameters in CS-Attack.py and run
   python "CS-Attack/untarget attack/CS-Attack.py"
   ```

## Key Parameters

- `degree`: Perturbation degree, controlling the maximum magnitude of pixel modifications (default: 255)
- `iteration_step_size`: Step size per iteration, controlling the magnitude of each modification (default: 0.017)
- `max_num_iterative`: Maximum number of iterations, automatically calculated based on degree and iteration_step_size
- `TAMPERING_RATIO`: Global variable controlling the proportion of pixels that can be modified (default: 0.1 for top 10% of pixels)

## Usage Notes

- The `TAMPERING_RATIO` parameter is now defined as a global variable in both attack scripts, making it easier to adjust
- Changing this ratio affects the number of pixels modified: higher values mean more pixels are modified, potentially increasing attack success rate but also making the perturbation more noticeable
- The default value of 0.1 (10% of pixels) provides a good balance between attack effectiveness and perturbation size

## Dependencies

- PyTorch
- NumPy
- PIL (Pillow)
- torchvision
- JSON

## Notes

1. Ensure the model weights file and class index file exist and the paths are correct
2. Original images need to be resized to 224x224
3. The attack process may take a long time, especially for large numbers of images
4. The `keep_ratio` parameter can be adjusted to balance attack effectiveness and perturbation size
5. This implementation uses EfficientNet-B0 as the default model, which can be changed to other models if needed