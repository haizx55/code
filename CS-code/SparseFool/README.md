# SparseFool Attack Implementation

## Abstract

SparseFool is a sparse perturbation-based adversarial example generation method that generates more stealthy adversarial examples by limiting the number of modified pixels. This implementation includes both targeted and untargeted attack versions, with L0 norm constraints to strictly control the number of modified pixels.

## Directory Structure

```
SparseFool/
├── target attack/            # Targeted attack implementation
│   └── SparseFool.py         # SparseFool targeted attack implementation
└── untarget attack/          # Untargeted attack implementation
    └── SparseFool.py         # SparseFool untargeted attack implementation
```

## Implementation Principle

The core idea of SparseFool is to generate adversarial examples through sparse perturbations and discretization, with the following steps:

1. **Gradient Computation**: Compute the model's gradients with respect to the input image to understand which pixels' modifications will have the greatest impact on the model's prediction
2. **Perturbation Application**: Apply perturbations based on gradients, but only retain modifications to pixels with larger gradients
3. **Discretization**: Convert continuous perturbations to discrete pixel values to ensure the generated adversarial examples are realistic and feasible
4. **Sparsity Control**: Limit the number of modified pixels according to the set ratio, retaining only the most impactful pixel modifications
5. **Iterative Optimization**: Repeat the above steps until the attack objective is achieved or the maximum number of iterations is reached

## Usage

### Targeted Attack

1. **Configure Parameters**:
   - `folder_path`: Path to the folder containing original images
   - `save_path_for_adversarial_samples`: Path to save adversarial samples
   - `weights_path`: Path to model weights file
   - `ratio`: Allowed ratio of modified pixels (default: 0.1)
   - `lambda_val`: Perturbation step size (default: 1.0)
   - `max_iter`: Maximum number of iterations (default: 255)

2. **Run Attack**:
   ```python
   # Configure parameters in SparseFool.py and run
   python "SparseFool/target attack/SparseFool.py"
   ```

### Untargeted Attack

1. **Configure Parameters**:
   - Same as targeted attack, but with different attack objectives

2. **Run Attack**:
   ```python
   # Configure parameters in SparseFool.py and run
   python "SparseFool/untarget attack/SparseFool.py"
   ```

## Key Parameters

- `ratio`: Allowed ratio of modified pixels (default: 0.1)
- `lambda_val`: Perturbation step size, controlling the magnitude of each iteration's perturbation (default: 1.0)
- `max_iter`: Maximum number of iterations (default: 255)

## Dependencies

- PyTorch
- NumPy
- PIL (Pillow)
- torchvision
- JSON (only required for targeted attack version)

## Notes

1. Ensure the model weights file exists and the path is correct
2. Original images need to be resized to 224x224
3. The attack process may take a long time, especially for large numbers of images
4. The `ratio` parameter can be adjusted to balance attack effectiveness and perturbation size
5. The targeted attack version by default selects the class with the 500th highest prediction probability as the attack target