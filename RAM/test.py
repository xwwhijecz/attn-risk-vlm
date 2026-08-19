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
from models.evaluation import evaluate_earliness, official_evaluation
from sklearn.metrics import roc_auc_score

seed = 123
np.random.seed(seed)
torch.manual_seed(seed)

def get_model_class(model_class_name):
    obj = getattr(model, model_class_name, None)
    if obj is None:
        raise ValueError(f'[Error] model {model_class_name} is not supported!')
    else:
        return obj

class Test:
    def __init__(self, data_dir, config_file, ckpt_file):
        self.data_dir = data_dir
        self.ckpt_file = ckpt_file
        
        self.configs = self.load_config(config_file)
        self.model_params = self.configs['model_params']
        self.test_params = self.configs['test_params']
        model_name = self.configs['model_class']
        self.strategy = self.test_params['strategy']
        if self.strategy == 'mini':
            self.phase = '5s'
        else:
            self.phase = self.test_params['phase']
        
        self.output_dir = os.path.dirname(ckpt_file) if ckpt_file else './result'
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s [%(levelname)s] %(message)s',
            handlers=[
                logging.FileHandler(os.path.join(self.output_dir, f'test.log'), encoding='utf-8'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)

        self.x_dim = self.model_params['x_dim']
        self.h_dim = self.model_params['h_dim']
        if self.phase == '4s':
            self.n_frame = 120
        elif self.phase == '2s':
            self.n_frame = 60
        else:
            self.n_frame = 150
        self.fps = 30
        
        self.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        
        self.logger.info(f"-> Loading Test Dataset Split: {self.phase}_{self.strategy}...")
        test_data = MyDataset(
            self.data_dir, 
            os.path.dirname(config_file), 
            self.phase, 
            self.strategy, 
            toTensor=True, 
            device=self.device
        )
        self.test_dataloader = DataLoader(
            dataset=test_data, batch_size=1, shuffle=False, drop_last=False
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
            raise FileNotFoundError(f"[CRITICAL ERROR] No checkpoint found at '{filename}'")

    def run_test(self):
        self.model.eval()
        losses_all = []
        
        all_pred_list = []      
        all_labels_list = []    
        all_toas_list = []      

        loop = tqdm(enumerate(self.test_dataloader), total=len(self.test_dataloader), desc="Testing Inference")

        with torch.no_grad():
            for i, (batch_det, batch_toas, batch_flow, batch_vid) in loop:
                total_bboxes = (batch_det[0, :, :, 0] != 0).sum().item()
                losses, all_outputs, labels, _ = self.model(
                    x=batch_flow, y=batch_det, toa=batch_toas, flow=batch_flow
                )
                loss_ce = losses['cross_entropy']
                if isinstance(loss_ce, torch.Tensor) and total_bboxes > 0:
                    losses_all.append(loss_ce.mean().item() / total_bboxes)
                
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
                video_frame_scores = video_frame_scores[:self.n_frame]

                video_global_label = 1 if (batch_det[0, :, :, 5] == 1.0).any().item() else 0
                video_t_ai = float(batch_toas[0].item())

                all_pred_list.append(video_frame_scores)
                all_labels_list.append(video_global_label)
                all_toas_list.append(video_t_ai)

        all_pred = np.array(all_pred_list, dtype=np.float32)       # (N, T)
        all_labels = np.array(all_labels_list, dtype=np.int32)     # (N,)
        all_toas = np.array(all_toas_list, dtype=np.float32)       # (N,)

        loss_test = np.mean(losses_all) if losses_all else 0.0

        mTTA_05 = evaluate_earliness(all_pred, all_labels, all_toas, fps=self.fps, thresh=0.5)
        AP, mTTA, TTA_R80 = official_evaluation(all_pred, all_labels, all_toas, fps=self.fps)
        
        all_vid_scores = [max(pred) if len(pred) > 0 else 0.0 for pred in all_pred]
        try:
            v_AUC = roc_auc_score(all_labels, all_vid_scores)
        except ValueError:
            v_AUC = 0.0

        self.logger.info("=" * 60)
        self.logger.info(f"[PHASE: {self.phase}]")
        self.logger.info(f"🔹 Test Loss   = {loss_test:.4f}")
        self.logger.info(f"🔹 v-AUC      = {v_AUC:.4f}  (Video-level Area Under ROC)")
        self.logger.info(f"🔹 AP         = {AP:.4f}  (Average Precision via P-R Curve)")
        self.logger.info(f"🔹 mTTA@0.5   = {mTTA_05:.4f}s (Earliness at Threshold 0.5)")
        self.logger.info(f"🔹 mTTA       = {mTTA:.4f}s (Mean Time-to-Accident)")
        self.logger.info(f"🔹 TTA@R80    = {TTA_R80:.4f}s (Time-to-Accident at Recall 80%)")
        self.logger.info("=" * 60)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='/media/wayne/27CD255760735841/MMAU-expand', help='Path to expanded .npz files')
    parser.add_argument('--config', default='./config/RAM.yaml', type=str, help='Path to config file')
    parser.add_argument('--ckpt_file', type=str, default='./result/RAM_full.pth', help='Path to specific .pth model file')
    args = parser.parse_args()

    test_processor = Test(args.data_dir, args.config, args.ckpt_file)
    test_processor.run_test()