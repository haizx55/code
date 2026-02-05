import os
import torch
from PIL import Image
from torchvision.models import efficientnet_b0
from torchvision import transforms
import numpy as np

folder_path = r"..."
save_path_for_adversarial_samples = r"..."
weights_path = r"..."
ratio = 0.1
model_current = efficientnet_b0

data_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
])


def get_discrete_validated_tensor(adv_tensor, x_0_tensor, ratio_limit, device):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(device)

    adv_pix = torch.clamp((adv_tensor * std + mean), 0, 1) * 255.0
    adv_pix_uint8 = adv_pix.round()

    org_pix = (x_0_tensor * std + mean) * 255.0
    org_pix_uint8 = org_pix.round()

    abs_diff = torch.abs(adv_pix_uint8 - org_pix_uint8).sum(dim=0)
    flat_diff = abs_diff.view(-1)
    max_pixels = int(224 * 224 * ratio_limit)

    threshold = torch.topk(flat_diff, max_pixels)[0][-1]
    mask = (abs_diff >= threshold).unsqueeze(0)

    final_pix_uint8 = torch.where(mask, adv_pix_uint8, org_pix_uint8)

    validated_tensor = (final_pix_uint8 / 255.0 - mean) / std
    return validated_tensor


def sparse_fool_untargeted_discrete(x_0, model, device, ratio_limit=0.1, lambda_val=1.0, max_iter=255):
    x_adv = x_0.clone().detach().requires_grad_(True)
    with torch.no_grad():
        orig_label = torch.argmax(model(x_0), dim=1).item()

    for it in range(max_iter):
        with torch.no_grad():
            x_discrete = get_discrete_validated_tensor(x_adv, x_0, ratio_limit, device)
            current_label = torch.argmax(model(x_discrete), dim=1).item()

        if current_label != orig_label:
            return x_discrete, it, orig_label, current_label

        x_adv.requires_grad_(True)
        output = model(x_adv)
        loss = output[0, orig_label]
        model.zero_grad()
        loss.backward()

        with torch.no_grad():
            v = -x_adv.grad.data
            threshold = torch.max(torch.abs(v)) * 0.02
            r_i = torch.where(torch.abs(v) > threshold, v, torch.zeros_like(v))
            x_adv.data += lambda_val * r_i
            x_adv.data = torch.clamp(x_adv.data, -2.1, 2.7)
        x_adv.grad.zero_()

    return x_discrete, it, orig_label, current_label

def save_result(tensor, save_path):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(tensor.device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(tensor.device)
    img = (tensor * std + mean).clamp(0, 1)
    transforms.ToPILImage()(img.squeeze(0).cpu()).save(save_path)


if __name__ == "__main__":
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model_current(num_classes=1000).to(device)
    model.load_state_dict(torch.load(weights_path))
    model.eval()

    if not os.path.exists(save_path_for_adversarial_samples):
        os.makedirs(save_path_for_adversarial_samples)

    file_list = sorted(os.listdir(folder_path), key=lambda x: int(''.join(filter(str.isdigit, x))))
    for file_name in file_list:
        img_p = os.path.join(folder_path, file_name)
        input_tensor = data_transform(Image.open(img_p).convert('RGB')).unsqueeze(0).to(device)
        adv_tensor, iters, old_l, new_l = sparse_fool_untargeted_discrete(input_tensor, model, device,
                                                                          ratio_limit=ratio)
        save_result(adv_tensor, os.path.join(save_path_for_adversarial_samples, file_name.split('.')[0] + ".png"))
        print(f"[{file_name}] {old_l} -> {new_l} (Iter: {iters})")