# JSMA Attack Implementation

## Abstract

JSMA (Jacobian-based Saliency Map Attack) is a Jacobian matrix-based adversarial example generation method that determines which pixels to modify by computing their saliency. This implementation includes both targeted and untargeted attack versions, with perturbation constraints to control the number of modified pixels.

## Directory Structure

```
JSMA/
├── target attack/            # Targeted attack implementation
│   └── JSMA attack.py        # JSMA targeted attack implementation
└── untarget attack/          # Untargeted attack implementation
    └── JSMA attack.py        # JSMA untargeted attack implementation
```

## Implementation Principle

The core idea of JSMA is to determine which pixels to modify by computing Jacobian matrices and saliency maps, with the following steps:

1. **Jacobian Matrix Computation**: Compute the partial derivatives of the model's output with respect to input pixels, forming a Jacobian matrix
2. **Saliency Map Generation**: Calculate the saliency of each pixel based on the Jacobian matrix to determine which pixels' modifications will have the greatest impact on the model's prediction
3. **Pixel Modification**: Select pixels for modification based on the saliency map, increasing pixel values that are beneficial for the target class for targeted attacks, or decreasing pixel values that are beneficial for the original class for untargeted attacks
4. **Iterative Optimization**: Repeat the above steps until the attack objective is achieved or the maximum number of iterations is reached

## Usage

### Targeted Attack

1. **Configure Parameters**:
   - `folder_path`: Path to the folder containing original images
   - `save_path_for_adversarial_samples`: Path to save adversarial samples
   - `json_path`: Path to class index file
   - `weights_path`: Path to model weights file
   - `ratio`: Allowed ratio of modified pixels (default: 0.1)

2. **Run Attack**:
   ```python
   # Configure parameters in JSMA attack.py and run
   python "JSMA/target attack/JSMA attack.py"
   ```

### Untargeted Attack

1. **Configure Parameters**:
   - Same as targeted attack, but with different attack objectives

2. **Run Attack**:
   ```python
   # Configure parameters in JSMA attack.py and run
   python "JSMA/untarget attack/JSMA attack.py"
   ```

## Key Parameters

- `ratio`: Allowed ratio of modified pixels (default: 0.1)
- `tampering_elements_max_num`: Maximum number of modified pixels, automatically calculated based on ratio
- `iterations_max_num`: Maximum number of iterations (default: calculated based on perturbation degree and step size)
- `number_of_tampered_pixels_per_round`: Number of pixels modified per iteration, calculated based on maximum number of modified pixels and maximum number of iterations

## Dependencies

- PyTorch
- NumPy
- PIL (Pillow)
- torchvision
- matplotlib
- json

## Notes

1. Ensure the model weights file and class index file exist and the paths are correct
2. Original images need to be resized to 224x224
3. The attack process may take a long time, especially for large numbers of images
4. The `ratio` parameter can be adjusted to balance attack effectiveness and perturbation size
5. The targeted attack version uses DenseNet121 as the default model, while the untargeted attack version uses GoogLeNet as the default model. These can be changed to other models if needed