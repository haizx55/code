# Adversarial Attack and Visualization Toolbox

## Abstract

This repository contains implementations of various adversarial attack methods and visualization tools for deep learning models. The goal is to provide a comprehensive toolbox for generating adversarial examples and analyzing model decision-making processes.

## Directory Structure

```
CS-code/
├── C&W/                    # Carlini & Wagner attack implementation
│   ├── target attack/      # Targeted C&W attack
│   ├── untarget attack/    # Untargeted C&W attack
│   └── README.md           # C&W attack documentation
├── CS-Attack/              # CS-Attack implementation
│   ├── target attack/      # Targeted CS-Attack
│   ├── untarget attack/    # Untargeted CS-Attack
│   └── README.md           # CS-Attack documentation
├── JSMA/                   # Jacobian-based Saliency Map Attack implementation
│   ├── target attack/      # Targeted JSMA attack
│   ├── untarget attack/    # Untargeted JSMA attack
│   └── README.md           # JSMA attack documentation
├── SparseFool/             # SparseFool attack implementation
│   ├── target attack/      # Targeted SparseFool attack
│   ├── untarget attack/    # Untargeted SparseFool attack
│   └── README.md           # SparseFool attack documentation
├── grad_CAM_ResNet18/      # Grad-CAM visualization tool
│   ├── grad_CAM.py         # Main Grad-CAM implementation
│   ├── utils.py            # Grad-CAM utility functions
│   └── README.md           # Grad-CAM documentation
├── README.md               # This file
└── requirements.txt        # Dependencies
```

## Overview of Attack Methods

### 1. C&W Attack

C&W (Carlini & Wagner) is an optimization-based adversarial example generation method that deceives models by minimizing perturbations. It includes both targeted and untargeted attack versions, with L0 norm constraints to control the number of modified pixels.

### 2. CS-Attack

CS-Attack is a gradient-based adversarial example generation method that generates adversarial examples by computing gradients and applying greedy perturbations. It includes both targeted and untargeted attack versions, with perturbation constraints to control the number of modified pixels.

### 3. JSMA Attack

JSMA (Jacobian-based Saliency Map Attack) is a Jacobian matrix-based adversarial example generation method that determines which pixels to modify by computing their saliency. It includes both targeted and untargeted attack versions, with perturbation constraints to control the number of modified pixels.

### 4. SparseFool Attack

SparseFool is a sparse perturbation-based adversarial example generation method that generates more stealthy adversarial examples by limiting the number of modified pixels. It includes both targeted and untargeted attack versions, with L0 norm constraints to strictly control the number of modified pixels.

## Visualization Tool

### Grad-CAM

Grad-CAM (Gradient-weighted Class Activation Mapping) is a technique for visualizing model decision-making processes by computing gradients to generate heatmaps that show which regions of an image the model focuses on when making predictions. This implementation is based on the ResNet18 model.

## Usage

Each attack method and visualization tool has its own detailed documentation in its respective README.md file. Please refer to those files for specific usage instructions.

### General Workflow

1. **Configure Parameters**: Set the required parameters in the respective attack or visualization script
2. **Run Attack/Visualization**: Execute the script to generate adversarial examples or visualizations
3. **Analyze Results**: Examine the generated adversarial examples or visualizations

## Dependencies

See `requirements.txt` for a complete list of dependencies.

## Notes

- All implementations have been tested with PyTorch 1.8.0+
- GPU acceleration is recommended for faster execution
- The default model for most attacks is EfficientNet-B0, but other models can be used
- The default model for Grad-CAM is ResNet18

## References

- Carlini, N., & Wagner, D. A. (2017). Towards evaluating the robustness of neural networks.
- Papernot, N., et al. (2016). The limitations of deep learning in adversarial settings.
- Moosavi-Dezfooli, S. M., et al. (2016). DeepFool: A simple and accurate method to fool deep neural networks.
- Selvaraju, R. R., et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization.