# Grad-CAM Visualization Tool

## Abstract

Grad-CAM (Gradient-weighted Class Activation Mapping) is a technique for visualizing model decision-making processes by computing gradients to generate heatmaps that show which regions of an image the model focuses on when making predictions. This implementation is based on the ResNet18 model and can be used to analyze model decision processes.

## Directory Structure

```
grad_CAM_ResNet18/
├── grad_CAM.py          # Main Grad-CAM implementation
└── utils.py             # Grad-CAM utility functions
```

## Implementation Principle

The core idea of Grad-CAM is to generate heatmaps through gradient computation, with the following steps:

1. **Forward Pass**: Pass the input image through the model to obtain the model's output and intermediate layer activations
2. **Backward Pass**: Compute gradients of the model's output with respect to the intermediate layer activations to obtain importance weights for each channel
3. **Weight Computation**: Perform global average pooling on the gradients to get weights for each channel
4. **Heatmap Generation**: Use the weights to weighted sum the intermediate layer activations to obtain the raw heatmap
5. **Heatmap Processing**: Apply ReLU activation and normalization to the raw heatmap to get the final heatmap
6. **Visualization**: Overlay the heatmap on the original image to generate the visualization result

## Usage

1. **Configure Parameters**:
   - `model_weight_path`: Path to model weights file
   - `input_folder_path`: Path to folder containing original images
   - `output_folder_path`: Path to save heatmap visualizations
   - `starting_image_number`: Starting image number to process (default: 1)

2. **Run Visualization**:
   ```python
   # Configure parameters in grad_CAM.py and run
   python "grad_CAM_ResNet18/grad_CAM.py"
   ```

## Key Parameters

- `target_layers`: Target layers for generating heatmaps, defaulting to the last convolutional layer of ResNet18
- `use_cuda`: Whether to use CUDA acceleration (default: False)
- `threshold_index`: Heatmap threshold index, defaulting to the top 10% of pixels

## Dependencies

- PyTorch
- NumPy
- PIL (Pillow)
- torchvision
- OpenCV

## Notes

1. Ensure the model weights file exists and the path is correct
2. Original images will be automatically resized to the input size required by the model
3. The heatmap generation process may take a long time, especially for large numbers of images
4. The `threshold_index` parameter can be adjusted to change the sensitivity of the heatmap
5. This implementation uses ResNet18 as the default model, which can be changed to other models if needed

## Output Results

After running, the tool will save the following in the specified output folder:

1. **Heatmap Overlay Images**: Visualization results with heatmaps overlaid on original images
2. **Classification Results**: Console output of the model's classification results for each image

## Extended Applications

The Grad-CAM visualization tool can be used in the following scenarios:

1. **Model Explanation**: Understanding which regions of the image the model focuses on when making predictions
2. **Model Debugging**: Analyzing why the model makes incorrect predictions
3. **Data Augmentation**: Generating more effective training data based on heatmaps
4. **Model Improvement**: Improving model architecture based on heatmap analysis results