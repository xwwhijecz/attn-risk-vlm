from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

from datetime import date
import time

import torch
from torch.utils.data import DataLoader
import models.model as model
from models.evaluation import evaluate_earliness, official_evaluation
from dataloader import MyDataset
import argparse
from tqdm import tqdm
import os
import logging
import numpy as np
import csv
import yaml
from sklearn.metrics import roc_auc_score

seed = 123
np.random.seed(seed)
torch.manual_seed(seed)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

def get_model_class(model_class_name):
    obj = getattr(model, model_class_name, None)
    if obj is None:
        raise ValueError(f'[Error] model {model_class_name} is not supported!')
    else:
        return obj

class Train:
    def __init__(self, data_dir, config_file, output_dir):
        self.data_dir = data_dir
        self.configs = self.load_config(config_file)
        self.model_params = self.configs['model_params']
        self.train_params = self.configs['train_params']
        model_name = self.configs['model_class']
        
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Setup Logging
        print('-> Initializing the log file...')
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s [%(levelname)s] %(message)s',
            handlers=[
                logging.FileHandler(os.path.join(self.output_dir, 'train.log')),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
        self.logger.info(f"Config File: {config_file} | Output Dir : {os.path.abspath(self.output_dir)} | Learning Rate: {self.train_params['lr']}")

        self.x_dim = self.model_params['x_dim']
        self.h_dim = self.model_params['h_dim']
        self.n_frame = 150
        self.fps = 30
        
        self.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        
        print('-> Building data loader...')
        train_data = MyDataset(self.data_dir, os.path.dirname(config_file), 'train', self.train_params['strategy'], toTensor=True, device=self.device)
        val_data = MyDataset(self.data_dir, os.path.dirname(config_file), 'val', self.train_params['strategy'], toTensor=True, device=self.device)
        
        self.train_dataloader = DataLoader(
            dataset=train_data, batch_size=self.train_params['batch_size'], shuffle=True, drop_last=True
        )
        self.val_dataloader = DataLoader(
            dataset=val_data, batch_size=self.train_params['batch_size'], shuffle=False, drop_last=True
        )

        print(f'-> Building model {model_name}...')
        self.model = get_model_class(model_name)(self.x_dim, self.h_dim, self.n_frame, self.fps)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), 
            lr=self.train_params['lr'],
            weight_decay=1e-4
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=15, eta_min=1e-6)
        self.model = self.model.to(device=self.device)    
        
        self.auc_max = 0
        self.ap_max = 0
        
        # Setup CSV log
        today = date.today().strftime("%b-%d-%Y")
        current_time = time.strftime("%H-%M-%S", time.localtime())
        self.result_csv = os.path.join(self.output_dir, f'result_{today}_{current_time}.csv')
        with open(self.result_csv, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([f"data_path: {self.data_dir}"])
            writer.writerow([f"x_dim: {self.model.x_dim}, base_h_dim: {self.model.h_dim}"])
            writer.writerow(['epoch', 'loss_val', 'roc_auc', 'ap'])

    def load_config(self, config_file):
        with open(config_file, 'r') as fid:
            configs = yaml.safe_load(fid)
        return configs
    
    def _load_checkpoint(self, filename):
        start_epoch = -1
        if os.path.isfile(filename):
            checkpoint = torch.load(filename, map_location=self.device)
            start_epoch = checkpoint['epoch']
            self.model.load_state_dict(checkpoint['model'])
            self.optimizer.load_state_dict(checkpoint['optimizer'])
            self.logger.info(f"-> Checkpoint loaded from {filename} (epoch {start_epoch})")
        else:
            self.logger.warning(f"[ERROR] no checkpoint found at '{filename}'")
        return start_epoch
    
    def train_epoch(self, epoch):
        self.model.train()
        loop = tqdm(enumerate(self.train_dataloader), total=len(self.train_dataloader), desc=f"Epoch [{epoch}/{self.train_params['epoch']}]")
        epoch_losses = []
        
        for i, (batch_det, batch_toas, batch_flow, batch_vid) in loop:
            self.optimizer.zero_grad()
            losses, _, _, video_logits = self.model(
                x=batch_flow,
                y=batch_det,
                toa=batch_toas,
                flow=batch_flow
            )
            total_bboxes = (batch_det[0, :, :, 0] != 0).sum().item()

            loss_ce = losses['cross_entropy']
            if not isinstance(loss_ce, torch.Tensor):
                # This indicates that this clip does not contain any tracked objects; skip this training round.
                continue
            loss = loss_ce.mean()
            loss_object = loss / (total_bboxes + 1e-5)

            video_label = 1 if (batch_det[0, :, :, 5] == 1.0).any().item() else 0
            t_ai = float(batch_toas[0].item())
            loss_video = self._exp_loss(video_logits[0], video_label, t_ai)
            
            total_loss = loss_object + 0.2*loss_video
            total_loss.backward()
            
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5)
            self.optimizer.step()
            epoch_losses.append(total_loss.item())
            loop.set_postfix(loss=total_loss.item())
            
        avg_loss = np.mean(epoch_losses)
        lr = self.optimizer.param_groups[0]['lr']
        self.logger.info(f"Epoch [{epoch}] Train Loss: {avg_loss:.4f} | LR: {lr}")
        return avg_loss

    def _exp_loss(self, pred, target_global, t_ai, fps=30.0):
        """
        pred: (T, 2) Frame-level prediction
        target_global: scalar 0 or 1 (global label for the video)

        Modified from https://github.com/JWFanggit/LOTVS-CAP/blob/main/src/model.py
        """
        T = pred.size(0)
        time_indices = torch.arange(0, T, device=pred.device, dtype=torch.float32)
        
        penalty = -torch.clamp(t_ai - time_indices - 1, min=0.0) / fps
        alpha = torch.exp(penalty)
        
        targets = torch.full((T,), target_global, dtype=torch.long, device=pred.device)
        ce_per_frame = torch.nn.functional.cross_entropy(pred, targets, reduction='none')
        
        if target_global == 1:
            loss = torch.mean(alpha * ce_per_frame)
        else:
            loss = torch.mean(ce_per_frame)
        return loss
    
    def val_epoch(self, epoch):
        self.model.eval()
        losses_all = []
        all_pred_list = []      # Shape: N x T
        all_labels_list = []    # Shape: (N,) -> [1, 0, 1...]
        all_toas_list = []      # Shape: (N,) -> [t_ai, t_ai...]

        loop = tqdm(enumerate(self.val_dataloader), total=len(self.val_dataloader), desc=f"Evaluating Epoch [{epoch}]")

        with torch.no_grad():
            for i, (batch_det, batch_toas, batch_flow, batch_vid) in loop:
                total_bboxes = (batch_det[0, :, :, 0] != 0).sum().item()
                losses, all_outputs, labels, video_logits = self.model(
                    x=batch_flow, y=batch_det, toa=batch_toas, flow=batch_flow
                )
                
                video_global_label = 1 if (batch_det[0, :, :, 5] == 1.0).any().item() else 0
                video_t_ai = float(batch_toas[0].item())
                
                loss_ce = losses['cross_entropy']
                if isinstance(loss_ce, torch.Tensor) and total_bboxes > 0:
                    loss_object = loss_ce.mean().item() / total_bboxes
                    loss_video = self._exp_loss(video_logits[0], video_global_label, video_t_ai).item()
                    losses_all.append(loss_object + 0.2*loss_video)
                
                video_frame_scores = []
                for t in range(len(all_outputs)):
                    frame = all_outputs[t]
                    if len(frame) == 0:
                        video_frame_scores.append(0.0)
                        continue
                    
                    frame_obj_scores = []
                    for j in range(len(frame)):
                        score = np.exp(frame[j][:, 1]) / np.sum(np.exp(frame[j]), axis=1)
                        frame_obj_scores.append(float(score[0]))
                    video_frame_scores.append(max(frame_obj_scores))
                
                while len(video_frame_scores) < self.n_frame:
                    video_frame_scores.append(0.0)
                    print(f'\n-> Less than the specified {self.n_frame}...')
                video_frame_scores = video_frame_scores[:self.n_frame]

                all_pred_list.append(video_frame_scores)
                all_labels_list.append(video_global_label)
                all_toas_list.append(video_t_ai)

        all_pred = np.array(all_pred_list, dtype=np.float32)       # Shape: (N, T)
        all_labels = np.array(all_labels_list, dtype=np.int32)     # Shape: (N,)
        all_toas = np.array(all_toas_list, dtype=np.float32)       # Shape: (N,)

        loss_val = np.mean(losses_all) if losses_all else 0.0
     
        mTTA_05 = evaluate_earliness(all_pred, all_labels, all_toas, fps=self.fps, thresh=0.5)
        AP, mTTA, TTA_R80 = official_evaluation(all_pred, all_labels, all_toas, fps=self.fps)
        all_vid_scores = [max(pred) if len(pred) > 0 else 0.0 for pred in all_pred]
        try:
            v_AUC = roc_auc_score(all_labels, all_vid_scores)
        except ValueError:
            v_AUC = 0.0

        self.logger.info(f"Epoch [{epoch}] Val Loss: {loss_val:.4f} | v-AUC: {v_AUC:.4f} | AP: {AP:.4f} | mTTA: {mTTA:.4f} | mTTA@0.5: {mTTA_05:.4f}s | TTA@R80: {TTA_R80:.4f}s")
        with open(self.result_csv, 'a+', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch, loss_val, v_AUC, AP, mTTA, TTA_R80])

        model_name = os.path.join(self.output_dir, f'{epoch}.pth')
        torch.save({'epoch': epoch, 'model': self.model.state_dict(), 'optimizer': self.optimizer.state_dict()}, model_name)
        self.logger.info(f"-> Model saved: {model_name}")
        return loss_val

    def train(self):
        start_epoch = -1
        
        if self.train_params.get('resume', False):
            print(f'-> Resume from checkpoint...')
            start_epoch = self._load_checkpoint(self.train_params.get('ckpt_file', ''))

        if self.train_params.get('tl', False):
            print('-> Applying transfer learning. Freezing base layers...')
            for name, param in self.model.named_parameters():
                if 'dense1' in name or 'dense2' in name or 'soft_attention' in name or 'soft_attention_cor' in name:
                    param.requires_grad = True
                else:
                    param.requires_grad = False
    
        for epoch in range(self.train_params['epoch']):
            if epoch <= start_epoch:
                continue

            for param in self.model.gru_net_cor.parameters():
                    param.requires_grad = False
                
            train_loss = self.train_epoch(epoch)
            val_loss = self.val_epoch(epoch)
            self.scheduler.step()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='/media/wayne/27CD255760735841/MMAU-expand', help='Path to root dir of .npz files')
    parser.add_argument('--config', default='./config/RAM.yaml', type=str, help='Path to config file in YAML format')
    parser.add_argument('--output_dir', type=str, default='./result', help='Save dir')
    args = parser.parse_args()
    print(args)

    train = Train(args.data_dir, args.config, args.output_dir)
    train.train()