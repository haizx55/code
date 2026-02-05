import json
import torch
import torchvision.transforms as transforms
import numpy as np
from PIL import Image
import os
from torchvision.models import efficientnet_b0

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

data_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
])

def sort_func(file_name):
    return int(''.join(filter(str.isdigit, file_name)))

def predict_image_path(image, index_path, weight_path, model_cnn):
    if isinstance(image, np.ndarray):
        img = Image.fromarray(image)
    img = data_transform(img)
    img = torch.unsqueeze(img, dim=0)
    with open(index_path, "r") as f:
        class_indict = json.load(f)
    model = model_cnn(num_classes=1000).to(device)
    model.load_state_dict(torch.load(weight_path))
    model.eval()
    with torch.no_grad():
        output = torch.squeeze(model(img.to(device))).cpu()
        classification_probability = torch.softmax(output, dim=0)
    predicted_class_index = torch.argmax(classification_probability).item()
    top500_prob, top500_indices = torch.topk(classification_probability, k=999)
    return predicted_class_index, top500_indices[499], output[predicted_class_index], output[top500_indices][499]


def predict_actual_top500_image_path(image, index_path, weight_path, model_cnn, target_label):
    if isinstance(image, np.ndarray):
        img = Image.fromarray(image)
    img = data_transform(img)
    img = torch.unsqueeze(img, dim=0)

    model = model_cnn(num_classes=1000).to(device)
    model.load_state_dict(torch.load(weight_path))
    model.eval()

    with torch.no_grad():
        output = torch.squeeze(model(img.to(device))).cpu()  # Original classification value (logit)
        classification_probability = torch.softmax(output, dim=0)  # Classification probability

    predicted_class_index = torch.argmax(classification_probability).item()  # Predicted class ID
    target_logit = output[target_label]  # Directly get the original classification value for the specified label ID
    target_prob = classification_probability[target_label]  # Optional: return the probability for the specified label

    return predicted_class_index, target_label, output[predicted_class_index], target_logit

def get_top_gradients(image, weight_path, index_path, model_cnn, target_label):
    # Image preprocessing
    if isinstance(image, np.ndarray):
        img = Image.fromarray(image)
    img = data_transform(img)
    img = torch.unsqueeze(img, dim=0)

    with open(index_path, "r") as f:
        class_indict = json.load(f)
    num_classes = len(class_indict)
    if target_label < 0 or target_label >= num_classes:
        raise ValueError(f"Specified label ID {target_label} is out of range (0~{num_classes - 1})")

    model = model_cnn(num_classes=num_classes).to(device)
    model.load_state_dict(torch.load(weight_path))
    model.eval()

    with torch.no_grad():
        output = torch.squeeze(model(img.to(device))).cpu()
        classification_probability = torch.softmax(output, dim=0)
    top1_index = torch.argmax(classification_probability).item()  # Predicted top1 class ID

    def calculate_gradient(index):
        img_copy = img.clone().to(device)
        img_copy.requires_grad_()  # Enable gradient tracking
        output = model(img_copy)
        pred_score = output[0, index]  # Get raw output (logit) for the specified class
        pred_score.backward(retain_graph=True)  # Backward pass to compute gradients
        gradients = img_copy.grad.cpu().detach()  # Extract gradients and detach from computation graph
        return gradients

    top1_gradient = calculate_gradient(top1_index)
    target_gradient = calculate_gradient(target_label)

    return top1_gradient.squeeze(0), target_gradient.squeeze(0), top1_index, target_label

def con_transform(original_matrix, adversarial_matrix, actual_image_matrix):
    adv_image = actual_image_matrix.copy()
    adversarial_matrix = adversarial_matrix
    factors = np.array([[0.229, 0.485], [0.224, 0.456], [0.225, 0.406]])
    scales = np.array([255, 255, 255])
    for c in range(3):
        actual_transform = original_matrix[c]
        adversarial_transform = adversarial_matrix[c]
        actual_image = actual_image_matrix[c]
        mask_greater = adversarial_transform > actual_transform
        mask_less = adversarial_transform < actual_transform
        mask_equal = adversarial_transform == actual_transform
        adv_image[c] = np.where(mask_greater,
                                np.ceil((adversarial_transform * factors[c][0] + factors[c][1]) * scales[c]),
                                np.where(mask_less,
                                         np.floor((adversarial_transform * factors[c][0] + factors[c][1]) * scales[c]),
                                         np.where(mask_equal, actual_image, adv_image[c])))
    adv_image = np.clip(adv_image, 0, 255)
    return adv_image


def generate_gradient_mask(gradient_500, gradient_1, keep_ratio=0.2):

    total_elements = gradient_500.size
    keep_count = int(total_elements * keep_ratio)

    gradient_abs = np.abs(gradient_500)

    threshold = np.sort(gradient_abs.flatten())[-keep_count]

    mask = (gradient_abs >= threshold).astype(np.float32)

    return mask

def greedy_perturbation(actual_matrix, original_matrix, grad_matrix_500, grad_matrix_1, B, output_val, degree=64, values=[-0.001, 0, 0.001], mask=np.zeros((3, 224, 224), dtype=np.float64)):
    adv_transform = actual_matrix.copy()
    diff = np.zeros_like(adv_transform)
    max_eps = {
        0: degree * (2.2489 + 2.1179) / 255,
        1: degree * (2.4285 + 2.0357) / 255,
        2: degree * (2.64 + 1.8044) / 255
    }

    for k in range(3):
        for i in range(224):
            for j in range(224):
                best_val = 0
                for val in values:
                    proposed = actual_matrix[k, i, j] + val
                    origin = original_matrix[k, i, j]
                    if abs(proposed - origin) > max_eps[k] or mask[k][i][j] != 1:
                        continue
                    if (actual_matrix[k, i, j] + val) * grad_matrix_500[k, i, j] > actual_matrix[k, i, j] * grad_matrix_500[k, i, j] \
                            and (actual_matrix[k, i, j] + val) * grad_matrix_1[k, i, j] < actual_matrix[k, i, j] * grad_matrix_1[k, i, j]:
                        best_val = val
                diff[k, i, j] = best_val

    new_output = B + np.sum((actual_matrix + diff) * grad_matrix_500)
    if new_output > output_val:
        return actual_matrix + diff
    else:
        return None

# File path configuration
actual_images_folder_absolute_path = r"..."
output_directory = r"..."
index_file_absolute_path = r"..."
weight_file_absolute_path = r"..."

with open(index_file_absolute_path, "r") as f:
    class_indict = json.load(f)

image_files = sorted([f for f in os.listdir(actual_images_folder_absolute_path) if f.endswith('.png')], key=sort_func)
degree = 255
iteration_step_size = 0.017
max_num_iterative = int(degree / 255 * (2.8214 + 0.4242) / iteration_step_size)
model_current = efficientnet_b0
specific_values = [-iteration_step_size, 0, iteration_step_size]
TAMPERING_RATIO = 0.1  # Tampering pixel ratio

for image_file in image_files:
    print(f"{image_file}")
    actual_image_absolute_path = os.path.join(actual_images_folder_absolute_path, image_file)
    image = Image.open(actual_image_absolute_path).resize((224, 224))
    actual_image = np.array(image)

    original_image_matrix = actual_image.copy()
    actual_image_matrix = np.array([
        actual_image[:, :, 0].astype(np.float64),
        actual_image[:, :, 1].astype(np.float64),
        actual_image[:, :, 2].astype(np.float64)
    ])
    actual_image_transform_matrix = np.array([
        ((actual_image_matrix[0] / 255) - 0.485) / 0.229,
        ((actual_image_matrix[1] / 255) - 0.456) / 0.224,
        ((actual_image_matrix[2] / 255) - 0.406) / 0.225
    ])
    original_transform_matrix = actual_image_transform_matrix.copy()

    actual_top1_idx, actual_top500_idx, out1, out500 = predict_image_path(actual_image, index_file_absolute_path, weight_file_absolute_path, model_current)
    origin_top1_g, origin_top500_g, top1_class, _ = get_top_gradients(actual_image, weight_file_absolute_path, index_file_absolute_path, model_current, actual_top500_idx)
    mask = generate_gradient_mask(origin_top500_g.cpu().numpy(), origin_top1_g.cpu().numpy(), keep_ratio=TAMPERING_RATIO)
    for it in range(max_num_iterative):
        print(f"{it + 1}")

        top1_gradient, top500_gradient, top1_idx, top500_idx = get_top_gradients(actual_image, weight_file_absolute_path, index_file_absolute_path, model_current, actual_top500_idx)
        actual_top1_idx, actual_top500_idx, out1, out500 = predict_actual_top500_image_path(actual_image, index_file_absolute_path, weight_file_absolute_path, model_current, actual_top500_idx)
        B500 = out500.item() - np.sum(actual_image_transform_matrix * top500_gradient.cpu().numpy())
        print(actual_top500_idx,out500,actual_top1_idx,out1)
        adv_transform_matrix = greedy_perturbation(
            actual_image_transform_matrix,
            original_transform_matrix,
            top500_gradient.cpu().numpy(),
            top1_gradient.cpu().numpy(),
            B500,
            out500.item(),
            degree=degree,
            values=specific_values,
            mask=mask
        )
        if adv_transform_matrix is not None:
            print("success")
            original_image_channel_R = original_image_matrix[:, :, 0].astype(np.float64)
            original_image_channel_G = original_image_matrix[:, :, 1].astype(np.float64)
            original_image_channel_B = original_image_matrix[:, :, 2].astype(np.float64)

            original_image_matrix_split = np.array([
                original_image_channel_R,
                original_image_channel_G,
                original_image_channel_B
            ])

            adv_image = con_transform(original_transform_matrix, adv_transform_matrix, original_image_matrix_split)

            mask_index = (mask == 0.0)

            origin_image = np.transpose(original_image_matrix, (2, 0, 1)).astype(np.uint8)
            adv_image[mask_index] = origin_image[mask_index]

            image_for_predict = np.transpose(adv_image, (1, 2, 0)).astype(np.uint8)

            adv_top1_idx, _, _, _ = predict_image_path(image_for_predict, index_file_absolute_path,
                                                       weight_file_absolute_path, model_current)

            if adv_top1_idx == actual_top500_idx:
                break
            else:
                actual_image = adv_image
                actual_image_matrix = np.array([
                    adv_image[0].astype(np.float64),
                    adv_image[1].astype(np.float64),
                    adv_image[2].astype(np.float64)
                ])
                actual_image_transform_matrix = np.array([
                    ((actual_image_matrix[0] / 255) - 0.485) / 0.229,
                    ((actual_image_matrix[1] / 255) - 0.456) / 0.224,
                    ((actual_image_matrix[2] / 255) - 0.406) / 0.225
                ])
                actual_image = np.transpose(actual_image, (1, 2, 0)).astype(np.uint8)
    adv_image_for_save = np.transpose(adv_image, (1, 2, 0)).astype(np.uint8)
    image_pil = Image.fromarray(adv_image_for_save)
    image_pil.save(os.path.join(output_directory, image_file))