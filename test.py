import os
import sys
import argparse
import warnings
import kornia
import numpy as np
import torch
import torch.nn as nn
import clip
from tqdm import tqdm
from torch.utils.data import DataLoader

import utils
from data_RGB import get_test_data
from FusionNet import FusionNet

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.CLIP_PromptNet import PromptNet
from utils.ReconstructNet import ReconstructNet

warnings.filterwarnings("ignore", category=UserWarning)


# ---------------------------------------------------------------------#
# Dataset Configuration
# ---------------------------------------------------------------------#
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.join(ROOT_DIR, 'dataset')
CHECKPOINT_ROOT = os.path.join(ROOT_DIR, 'checkpoints')
RESULT_ROOT = os.path.join(ROOT_DIR, 'results')

DATASET_CONFIG = {
    'mfnet': {
        'num_classes': 9,
        'text': ['background', 'car', 'person', 'bike', 'curve', 'car stop', 'guardrail', 'color cone', 'bump'],
    },
    'whu': {
        'num_classes': 8,
        'text': ['background', 'farmland', 'city', 'village', 'water', 'forest', 'road', 'others'],
    },
    'potsdam': {
        'num_classes': 6,
        'text': ['impervious surfaces', 'building', 'low vegetation', 'tree', 'car', 'clutter'],
    },
}


# ---------------------------------------------------------------------#
# Arguments
# ---------------------------------------------------------------------#
parser = argparse.ArgumentParser(description='Image Fusion using FusionNet')

parser.add_argument('--dataset', default='mfnet', type=str, choices=list(DATASET_CONFIG.keys()))
parser.add_argument('--input_dir', default=None, type=str)
parser.add_argument('--result_dir', default=None, type=str)
parser.add_argument('--gpus', default='0', type=str)
parser.add_argument('--num_workers', default=4, type=int)

args = parser.parse_args()

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus

device = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------#
# Load Model Weights
# ---------------------------------------------------------------------#
def load_weights(model, weights):
    checkpoint = torch.load(weights, map_location='cpu')
    state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint
    state_dict = {k[7:] if k.startswith('module.') else k: v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)
    return model


# ---------------------------------------------------------------------#
# Model Initialization
# ---------------------------------------------------------------------#
def build_model(dataset):

    config = DATASET_CONFIG[dataset]
    num_classes = config['num_classes']
    text = ['']*num_classes
    # text = config['text']

    # Checkpoint Paths
    checkpoint_dir = os.path.join(CHECKPOINT_ROOT, dataset)

    fusion_weights = os.path.join(checkpoint_dir, f'{dataset}_fus.pth')
    prompt_weights = os.path.join(checkpoint_dir, f'{dataset}_prompt.pth')
    reconstruct_ir_weights = os.path.join(checkpoint_dir, f'{dataset}_rec_ir.pth')
    reconstruct_vi_weights = os.path.join(checkpoint_dir, f'{dataset}_rec_vi.pth')

    # CLIP and PromptNet
    model_clip, _ = clip.load("RN50", device=device)
    model_prompt = PromptNet(model_clip, text, num_classes).to(device)
    model_prompt = load_weights(model_prompt, prompt_weights)

    # Infrared Reconstruction Network
    model_sr_ir = ReconstructNet().to(device)
    model_sr_ir = load_weights(model_sr_ir, reconstruct_ir_weights)

    # Visible Reconstruction Network
    model_sr_rgb = ReconstructNet().to(device)
    model_sr_rgb = load_weights(model_sr_rgb, reconstruct_vi_weights)

    # Fusion Network
    fusion_model = FusionNet(model_prompt, model_sr_ir, model_sr_rgb).to(device)
    fusion_model = load_weights(fusion_model, fusion_weights)

    if device == "cuda":
        fusion_model = nn.DataParallel(fusion_model)

    fusion_model.eval()

    print("===> Testing using weights:", fusion_weights)

    return fusion_model


# ---------------------------------------------------------------------#
# Dataset Testing
# ---------------------------------------------------------------------#
def test(dataset):

    # Dataset Paths
    input_dir = args.input_dir or os.path.join(DATA_ROOT, 'test', dataset)
    result_dir = args.result_dir or os.path.join(RESULT_ROOT, dataset)

    print("=" * 70)
    print(f"Dataset:     {dataset}")
    print(f"Device:      {device}")
    print(f"Input Dir:   {input_dir}")
    print(f"Result Dir:  {result_dir}")
    print("=" * 70)

    # Model Initialization
    fusion_model = build_model(dataset)

    # Dataset and DataLoader
    test_dataset = get_test_data(input_dir)
    test_loader = DataLoader(dataset=test_dataset, batch_size=1, shuffle=False, num_workers=args.num_workers, drop_last=False, pin_memory=True)

    # Result Directories
    result_dir_ir = os.path.join(result_dir, 'ir')
    result_dir_rgb = os.path.join(result_dir, 'rgb')

    utils.mkdir(result_dir_ir)
    utils.mkdir(result_dir_rgb)

    # Inference
    with torch.no_grad():
        for ii, data_test in enumerate(tqdm(test_loader, desc=f'Testing {dataset}'), 0):

            if device == "cuda":
                torch.cuda.ipc_collect()

            input_ir = data_test[0].to(device)
            input_rgb = data_test[1].to(device)
            filenames = data_test[2]

            # Image Fusion
            input_hsv = kornia.color.rgb_to_hsv(input_rgb)
            res_ir, res_v, _, _, _, _ = fusion_model(input_ir[:, :1, :, :], input_hsv[:, 2:, :, :], input_ir, input_rgb)

            # Image Reconstruction
            res_ir = torch.clamp(res_ir, 0, 1)
            res_hsv = torch.cat((input_hsv[:, 0:1, :, :], input_hsv[:, 1:2, :, :], torch.clamp(res_v, 0, 1)), dim=1)
            res_rgb = kornia.color.hsv_to_rgb(res_hsv)

            ones = torch.ones_like(res_ir)
            zeros = torch.zeros_like(res_ir)

            # Infrared Image: [0, 1] -> [0, 255]
            res_ir = torch.where(res_ir > ones, ones, res_ir)
            res_ir = torch.where(res_ir < zeros, zeros, res_ir)
            res_ir = res_ir.permute(0, 2, 3, 1).cpu().detach().numpy()
            res_ir = np.uint8(255.0 * res_ir)

            # Visible Image: [0, 1] -> [0, 255]
            res_rgb = torch.where(res_rgb > ones, ones, res_rgb)
            res_rgb = torch.where(res_rgb < zeros, zeros, res_rgb)
            res_rgb = res_rgb.permute(0, 2, 3, 1).cpu().detach().numpy()
            res_rgb = np.uint8(255.0 * res_rgb)

            # Save Results
            for batch in range(len(res_ir)):
                ir_img = res_ir[batch]
                utils.save_img(os.path.join(result_dir_ir, filenames[batch] + '.png'), ir_img)

                rgb_img = res_rgb[batch]
                utils.save_img(os.path.join(result_dir_rgb, filenames[batch] + '.png'), rgb_img)

    print(f"===> Testing {dataset} completed.")
    print(f"===> Results saved to: {result_dir}")


# ---------------------------------------------------------------------#
# Main
# ---------------------------------------------------------------------#
if __name__ == '__main__':
    test(args.dataset)