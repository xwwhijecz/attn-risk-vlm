import argparse
import os
import yaml
import logging
import numpy as np
from tqdm import tqdm

import torch
from torch.utils.data import DataLoader
import models.model as model
from dataloader import MyDataset

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image

seed = 123
np.random.seed(seed)
torch.manual_seed(seed)

def get_model_class(model_class_name):
    obj = getattr(model, model_class_name, None)
    if obj is None:
        raise ValueError(f'[Error] model {model_class_name} is not supported!')
    else:
        return obj

class Demo:
    def __init__(self, data_dir, rgb_dir, config_file, ckpt_file):
        self.data_dir = data_dir
        self.rgb_dir = rgb_dir  
        self.ckpt_file = ckpt_file
        
        self.configs = self.load_config(config_file)
        self.model_params = self.configs['model_params']
        self.test_params = self.configs['test_params']
        self.strategy = self.test_params['strategy']
        self.phase = self.test_params['phase']
        model_name = self.configs['model_class']
        
        self.output_dir = os.path.dirname(ckpt_file) if ckpt_file else './result'
        os.makedirs(self.output_dir, exist_ok=True)
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s [%(levelname)s] %(message)s',
            handlers=[
                logging.FileHandler(os.path.join(self.output_dir, f'demo.log'), encoding='utf-8'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)

        self.x_dim = self.model_params['x_dim']
        self.h_dim = self.model_params['h_dim']
        self.n_frame = 150
        self.fps = 30
        
        self.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        
        self.logger.info(f"-> Loading Demo Dataset Split [Strategy: {self.strategy}]...")
        demo_data = MyDataset(
            self.data_dir, 
            os.path.dirname(config_file), 
            self.phase, 
            self.strategy, 
            toTensor=True, 
            device=self.device
        )
        self.demo_dataloader = DataLoader(
            dataset=demo_data, batch_size=1, shuffle=False, drop_last=False
        )

        print(f'-> Building model {model_name}...')
        self.model = get_model_class(model_name)(self.x_dim, self.h_dim, self.n_frame, self.fps)
        self.model = self.model.to(device=self.device)
        self._load_checkpoint(self.ckpt_file)

    def load_config(self, config_file):
        with open(config_file, 'r') as fid:
            return yaml.safe_load(fid)
    
    def _load_checkpoint(self, filename):
        if os.path.isfile(filename):
            checkpoint = torch.load(filename, map_location=self.device)
            self.model.load_state_dict(checkpoint['model'])
            self.logger.info(f"-> Best Checkpoint loaded successfully from {filename} (Saved at epoch {checkpoint['epoch']})")
        else:
            raise FileNotFoundError(f"[ERROR] No checkpoint found at '{filename}'")

    def run_demo(self):
        self.model.eval()
        loop = tqdm(enumerate(self.demo_dataloader), total=len(self.demo_dataloader), desc="Demo Inference")
        
        with torch.no_grad():
            for i, (batch_det, batch_toas, batch_flow, batch_vid) in loop:
                total_bboxes = (batch_det[0, :, :, 0] != 0).sum().item()
                if total_bboxes == 0:
                    continue

                _, all_outputs, labels, video_logits_tensor = self.model(
                    x=batch_flow, y=batch_det, toa=batch_toas, flow=batch_flow
                )
                
                fused_logits = video_logits_tensor[0].cpu().numpy()
                video_frame_scores = []
                logit_bias = 1.3
                
                for t in range(fused_logits.shape[0]):
                    logits = fused_logits[t].copy()
                    logits[1] += logit_bias
                    exp_logits = np.exp(logits)
                    score = exp_logits[1] / np.sum(exp_logits)
                    video_frame_scores.append(float(score))
            
                actual_frames = fused_logits.shape[0]
                video_frame_scores = video_frame_scores[:actual_frames]

                video_global_label = 1 if (batch_det[0, :, :, 5] == 1.0).any().item() else 0
                video_t_ai = float(batch_toas[0].item())
                video_name_raw = batch_vid[0] if isinstance(batch_vid, (list, tuple)) else batch_vid

                if '@' in video_name_raw:
                    video_name, start_frame_str = video_name_raw.split('@')
                    start_frame = int(start_frame_str)
                else:
                    video_name = video_name_raw
                    start_frame = 0
                
                if '/' in video_name:
                    accident_type, folder_name = video_name.split('/')
                else:
                    self.logger.warning(f"Skip invalid video_name format: {video_name}")
                    continue

                video_rgb_dir = None
                for dataset_name in ["CAP-DATA", "DADA-DATA"]:
                    potential_dir = os.path.join(self.rgb_dir, dataset_name, accident_type, folder_name, "images")
                    if os.path.exists(potential_dir):
                        video_rgb_dir = potential_dir
                        break
                
                if video_rgb_dir is None:
                    video_rgb_dir = os.path.join(self.rgb_dir, video_name)

                pred_toa = -1
                for idx, score in enumerate(video_frame_scores):
                    if score >= 0.5:
                        pred_toa = idx
                        break
                
                self.logger.info(f"\n[Video Report] {video_name}")
                self.logger.info(f"  - Ground Truth Label: {video_global_label}")
                self.logger.info(f"  - Ground Truth t_ai  : {video_t_ai if video_global_label == 1 else 'N/A (Negative)'} frame")
                self.logger.info(f"  - Predicted t_ai     : {f'{pred_toa} frame' if pred_toa != -1 else 'No Accident Predicted (>0.5)'}")

                if pred_toa == -1:
                    frames_to_pick_relative = [
                        max(0, min(actual_frames - 1, 45)),
                        max(0, min(actual_frames - 1, 75)),
                        max(0, min(actual_frames - 1, 105))
                    ]
                    sub_folder = 'negative'
                else:
                    frames_to_pick_relative = [
                        max(0, min(actual_frames - 1, pred_toa)),
                        max(0, min(actual_frames - 1, pred_toa + 15)),
                        max(0, min(actual_frames - 1, pred_toa + 30))
                    ]
                    sub_folder = 'positive'
                frames_to_pick = [start_frame + f for f in frames_to_pick_relative]
                
                fig = plt.figure(figsize=(15, 7.0))
                gs = gridspec.GridSpec(2, 3, height_ratios=[1.4, 1])
                
                for col_idx, f_num in enumerate(frames_to_pick):
                    ax_img = fig.add_subplot(gs[0, col_idx])
                    
                    possible_names = [f"{f_num+1:06d}.jpg", f"{f_num:06d}.jpg", f"{f_num+1:05d}.jpg", f"{f_num:05d}.jpg"]
                    img_path = None
                    for name in possible_names:
                        p = os.path.join(video_rgb_dir, name)
                        if os.path.exists(p):
                            img_path = p
                            break
                            
                    if img_path and os.path.exists(img_path):
                        img = Image.open(img_path)
                        ax_img.imshow(img)
                        ax_img.set_title(f"Frame {f_num-start_frame}", fontsize=14)
                    else:
                        ax_img.text(0.5, 0.5, f"-> Missing Image\nFrame {f_num}", ha='center', va='center', color='gray', fontsize=12)
                        ax_img.set_title(f"-> Frame {f_num} (Not Found)", fontsize=14, color='red')
                        
                    ax_img.axis('off')  
                
                ax_curve = fig.add_subplot(gs[1, :])
                frames_x = np.arange(actual_frames)
                window_size = 5
                scores_np = np.array(video_frame_scores)
                pad_size = window_size // 2
                padded_scores = np.pad(scores_np, pad_size, mode='edge')
                smoothed_scores = np.convolve(padded_scores, np.ones(window_size)/window_size, mode='valid')

                ax_curve.plot(frames_x, smoothed_scores, color='#E74C3C', linewidth=3.0, label='Risk Probability')
                ax_curve.axhline(y=0.5, color='gray', linestyle='--', linewidth=1.0, label='Threshold (0.5)')
                
                if video_global_label == 1 and video_t_ai > 0:
                    ax_curve.axvline(x=video_t_ai, color='#2ECC71', linestyle='-', linewidth=2.5, label=f'True t_ai')
                if pred_toa != -1:
                    ax_curve.axvline(x=pred_toa, color='#3498DB', linestyle=':', linewidth=2.5, label=f'Pred t_ai')
                
                ax_curve.set_xlim(0, actual_frames - 1)
                ax_curve.set_ylim(0.0, 1.05)
                ax_curve.set_xlabel('Time (Frames)', fontsize=15)
                ax_curve.set_ylabel('Probability', fontsize=15)
                ax_curve.tick_params(axis='both', which='major', labelsize=13)
                ax_curve.grid(True, linestyle=':', alpha=0.6)
                ax_curve.legend(loc='upper left', fontsize=13)

                clean_name = video_name.replace('/', '_')
                save_dir = os.path.join(self.output_dir, sub_folder)
                os.makedirs(save_dir, exist_ok=True)
                save_path = os.path.join(save_dir, f"demo_{clean_name}.png")
                plt.tight_layout()
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
                plt.close(fig)
                self.logger.info(f"-> Visualization saved beautifully to: {save_path}\n" + "-"*50)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--npz_dir', type=str, default='/media/wayne/27CD255760735841/MMAU-expand', help='Path to expanded .npz files')
    parser.add_argument('--rgb_dir', type=str, default="/home/wayne/Documents/MMAU", help="Path to RGB image folder")
    parser.add_argument('--config', default='./config/RAM.yaml', type=str, help='Path to config file')
    parser.add_argument('--ckpt_file', type=str, default='./result/RAM_full.pth', help='Path to specific .pth model file')
    args = parser.parse_args()

    demo_pipeline = Demo(
        data_dir=args.npz_dir,
        rgb_dir=args.rgb_dir,
        config_file=args.config,
        ckpt_file=args.ckpt_file
    )
    demo_pipeline.run_demo()