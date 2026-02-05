# C&W Attack Implementation

## Abstract

C&W (Carlini & Wagner) attack is an optimization-based adversarial example generation method that deceives models by minimizing perturbations. This implementation includes both targeted and untargeted attack versions, with L0 norm constraints to control the number of modified pixels.

## Directory Structure

```
C&W/
├── target attack/            # Targeted attack implementation
│   ├── CW.py                 # Core C&W attack algorithm
│   ├── CW attack.py          # L0-norm constrained C&W attack
│   └── attack.py             # Attack base class
└── untarget attack/          # Untargeted attack implementation
    ├── CW.py                 # Core C&W attack algorithm
    ├── CW attack.py          # L0-norm constrained C&W attack
    └── attack.py             # Attack base class
```

## Implementation Principle

The core idea of C&W attack is to generate adversarial examples through optimization methods, with the following steps:

1. **Space Transformation**: Convert the input image to tanh space for easier optimization
2. **Loss Function**: Minimize the L2 norm of perturbations while maximizing the attack objective (for targeted attacks, maximize the target class score; for untargeted attacks, make the model predict incorrectly)
3. **Optimization Process**: Use Adam optimizer to iteratively optimize and generate adversarial examples
4. **L0 Constraint**: After optimization, retain only the most critical modifications based on gradient impact to limit the number of modified pixels

## Usage

### Targeted Attack

1. **Configure Parameters**:
   - `folder_path`: Path to the folder containing original images
   - `save_path_for_adversarial_samples`: Path to save adversarial samples
   - `weights_path`: Path to model weights file
   - `tampering_ratio`: Allowed ratio of modified pixels (default: 0.1)

2. **Run Attack**:
   ```python
   # Configure parameters in CW attack.py and run
   python "C&W/target attack/CW attack.py"
   ```

### Untargeted Attack

1. **Configure Parameters**:
   - Same as targeted attack, but with different attack objectives

2. **Run Attack**:
   ```python
   # Configure parameters in CW attack.py and run
   python "C&W/untarget attack/CW attack.py"
   ```

## Key Parameters

- `c`: Weight of adversarial loss in the loss function (default: 100)
- `kappa`: Threshold parameter for adversarial loss (default: 0)
- `steps`: Number of optimization iterations (default: 140)
- `lr`: Optimizer learning rate (default: 0.01)
- `tampering_ratio`: Allowed ratio of modified pixels (default: 0.1)

## Dependencies

- PyTorch
- NumPy
- PIL (Pillow)
- torchvision

## Notes

1. Ensure the model weights file exists and the path is correct
2. Original images need to be resized to 224x224
3. The attack process may take a long time, especially for large numbers of images
4. The `tampering_ratio` parameter can be adjusted to balance attack effectiveness and perturbation size