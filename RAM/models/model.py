from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

# import inspect
from torch.nn.parameter import Parameter
import torch
import torch.nn as nn
from torch.autograd import Variable
import torch.nn.functional as F
import numpy as np
import sys
from torch.autograd import Variable


class GRUNet(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, n_layers, output_cor_dim):
        super(GRUNet, self).__init__()
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.dropout = [0.5, 0.5]
        self.output_cor_dim = output_cor_dim
        self.gru = nn.GRU(input_dim, hidden_dim, n_layers, batch_first=True)
        for name, param in self.gru.named_parameters():
            if 'bias' in name:
                nn.init.constant_(param, 0.0)
            elif 'weight_ih' in name:
                nn.init.kaiming_normal_(param)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param)
        self.dense1 = torch.nn.Linear(hidden_dim+output_cor_dim, 256)
        self.dense2 = torch.nn.Linear(256, output_dim)
        self.relu = nn.ReLU()

    def forward(self, x, h, output_cor):

        out, h = self.gru(x, h)
        out = torch.cat([out, output_cor], dim=-1)
        out = F.dropout(out[:, -1], self.dropout[0])  # optional
        out = self.relu(self.dense1(out))
        out = F.dropout(out, self.dropout[1])
        out = self.dense2(out)

        return out, h


class CorGRU(nn.Module):
    def __init__(self, input_dim, hidden_dim, n_layers):
        super(CorGRU, self).__init__()
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.gru = nn.GRU(input_dim, hidden_dim, n_layers, batch_first=True)
        for name, param in self.gru.named_parameters():
            if 'bias' in name:
                nn.init.constant_(param, 0.0)
            elif 'weight_ih' in name:
                nn.init.kaiming_normal_(param)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param)

    def forward(self, x, h):
        out, h = self.gru(x, h)
        return out, h


class flow_GRUNet(nn.Module):
    def __init__(self, input_dim, hidden_dim, n_layers):
        super(flow_GRUNet, self).__init__()
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.gru = nn.GRU(input_dim, hidden_dim, n_layers, batch_first=True)
        for name, param in self.gru.named_parameters():
            if 'bias' in name:
                nn.init.constant_(param, 0.0)
            elif 'weight_ih' in name:
                nn.init.kaiming_normal_(param)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param)

    def forward(self, x, h):
        out, h = self.gru(x, h)
        return out, h


class SpatialAttention(nn.Module):
    """
    Applied soft attention on the hidden representation of all the objects in a frame.
    """

    def __init__(self, h_dim):
        super(SpatialAttention, self).__init__()
        self.weight = nn.Parameter(torch.Tensor(h_dim, 1))  # hidden representation dimension is 256
        self.softmax = nn.Softmax(dim=1)
        import math
        torch.nn.init.kaiming_normal_(self.weight, a=math.sqrt(5))

    def forward(self, h_all_in):
        """
        :h_all_in - dictionary containing object tracking id and hidden representation of size 2 x 1 x 256 each
        :output - dictionary with the same shape of h_all_in
        """
        k = []
        v = []
        for key in h_all_in:
            v.append(h_all_in[key])
            k.append(key)

        if len(v) != 0:
            h_in = torch.cat([element for element in v], dim=1)
            m = torch.tanh(h_in)
            alpha = torch.softmax(torch.matmul(m, self.weight), 1)
            roh = torch.mul(h_in, alpha)
            list_roh = []
            for i in range(roh.size(1)):
                list_roh.append(roh[:, i, :].unsqueeze(1).contiguous())

            h_all_in = {}
            for ke, value in zip(k, list_roh):
                h_all_in[ke] = value

        return h_all_in

class RAMNet(nn.Module):
    def __init__(self, x_dim, h_dim, n_frames=100, fps=30.0):
        super(RAMNet, self).__init__()
        self.x_dim = x_dim
        self.h_dim = h_dim
        self.fps = fps
        self.n_frames = n_frames
        self.n_layers = 2
        self.phi_x = nn.Sequential(
            nn.Linear(x_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, h_dim),
            nn.ReLU()
        )

        self.n_layers_cor = 1
        self.h_dim_cor = 32
        self.gru_net = GRUNet(h_dim + h_dim + 1, h_dim, 2, self.n_layers, self.h_dim_cor)

        # GRU for flow image
        self.flow_gru = flow_GRUNet(256, h_dim, self.n_layers)
        self.flow_classifier = nn.Linear(h_dim, 2)
        self.weight = torch.Tensor([0.5, 1]).cuda()  

        self.gru_net_cor = CorGRU(4, self.h_dim_cor, self.n_layers_cor)
        self.soft_attention = SpatialAttention(h_dim)
        self.soft_attention_cor = SpatialAttention(self.h_dim_cor)
        self.ce_loss = torch.nn.CrossEntropyLoss(weight=self.weight, reduction='mean')

    def forward(self, x, y, toa, flow, hidden_in=None, testing=False):
        """
        :param x (batchsize, nFrames, 1+maxBox, Xdim)
        :param y (batchsize, nFrames, maxBox, 7) -> [Track_ID, x1, y1, x2, y2, Risk_Label, Saliency_Prior]
        :toa (batchsize, 1)
        """
        losses = {'cross_entropy': 0}
        h = Variable(torch.zeros(self.n_layers, x.size(0),  self.h_dim))
        h = h.to(x.device)
        h_all_in = {}
        h_all_out = {}

        h_all_in_cor = {}
        h_all_out_cor = {}

        all_outputs = []
        all_labels = []
        video_logits = []

        h_global = Variable(torch.zeros(self.n_layers, x.size(0), self.h_dim)).to(x.device)

        for t in range(x.size(1)):
            inp = flow[:, t]  # 1 x 31 x 2048
            x_val = self.phi_x(inp)
            img_embed = x_val[:, 0, :].unsqueeze(1)  
            global_out, h_global = self.flow_gru(img_embed, h_global)
            global_logit = self.flow_classifier(global_out[:, -1, :]).view(-1)

            img_embed = img_embed.repeat(1, 30, 1)  
            obj_embed = x_val[:, 1:, :]   
            x_t = torch.cat([obj_embed, img_embed], dim=-1)  # 1 x 30 x 512
            
            h_all_out = {}
            h_all_out_cor = {}
            h_all_out_flow = {}
            frame_outputs = []
            frame_labels = []
            frame_logits = []
            
            for bbox in range(30):
                if y[0][t][bbox][0] == 0:  
                    continue
                else:
                    track_id = str(y[0][t][bbox][0].cpu().detach().numpy())
                    if track_id in h_all_in:
                        unnormalized_cor = y[0][t][bbox]  
                        norm_cor = torch.tensor([
                            unnormalized_cor[1]/1080, 
                            unnormalized_cor[2]/720, 
                            unnormalized_cor[3]/1080, 
                            unnormalized_cor[4]/720
                        ], dtype=torch.float32, device=x.device)

                        norm_cor = norm_cor.unsqueeze(0).unsqueeze(0) 

                        h_in_cor = h_all_in_cor[track_id]
                        output_cor, h_out_cor = self.gru_net_cor(norm_cor, h_in_cor)
                        h_all_out_cor[track_id] = h_out_cor
                        h_in = h_all_in[track_id]  

                        x_obj = x_t[0][bbox].unsqueeze(0).unsqueeze(0)  # 1 x 1 x 512
                        s_prior = y[0][t][bbox][6].view(1, 1, 1).to(x.device)
                        x_obj = torch.cat([x_obj, s_prior], dim=-1)  # 1 x 1 x 513

                        output, h_out = self.gru_net(x_obj, h_in, output_cor)  
                        frame_logits.append(output.view(-1))
                        
                        target = y[0][t][bbox][5].to(torch.long)
                        target = torch.as_tensor([target], device=torch.device('cuda'))

                        loss = self.ce_loss(output, target)
                        losses['cross_entropy'] += loss
                        frame_outputs.append(output.detach().cpu().numpy())
                        frame_labels.append(y[0][t][bbox][5].detach().cpu().numpy())
                        h_all_out[track_id] = h_out  
                    else:  # If object was not found in the previous frame
                        unnormalized_cor = y[0][t][bbox]  
                        norm_cor = torch.tensor([
                            unnormalized_cor[1]/1080, 
                            unnormalized_cor[2]/720, 
                            unnormalized_cor[3]/1080, 
                            unnormalized_cor[4]/720
                        ], dtype=torch.float32, device=x.device)

                        norm_cor = norm_cor.unsqueeze(0).unsqueeze(0)

                        h_in_cor = Variable(torch.zeros(self.n_layers_cor, x.size(0),  self.h_dim_cor)).to(x.device)
                        output_cor, h_out_cor = self.gru_net_cor(norm_cor, h_in_cor)
                        
                        h_in = Variable(torch.zeros(self.n_layers, x.size(0),  self.h_dim)).to(x.device)  
                        x_obj = x_t[0][bbox].unsqueeze(0).unsqueeze(0)  

                        s_prior = y[0][t][bbox][6].view(1, 1, 1).to(x.device)
                        x_obj = torch.cat([x_obj, s_prior], dim=-1)  # 1 x 1 x 513

                        output, h_out = self.gru_net(x_obj, h_in, output_cor)  
                        frame_logits.append(output.view(-1))
                        
                        target = y[0][t][bbox][5].to(torch.long)
                        target = torch.as_tensor([target], device=torch.device('cuda'))
                        loss = self.ce_loss(output, target)
                        losses['cross_entropy'] += loss
                        frame_outputs.append(output.detach().cpu().numpy())
                        frame_labels.append(y[0][t][bbox][5].detach().cpu().numpy())
                        h_all_out[track_id] = h_out  
                        h_all_out_cor[track_id] = h_out_cor

            all_outputs.append(frame_outputs)
            all_labels.append(frame_labels)
            if len(frame_logits) > 0:
                stacked_logits = torch.stack(frame_logits)
                max_idx = torch.argmax(stacked_logits[:, 1])
                max_obj_logit = stacked_logits[max_idx]
                final_frame_logit = 0.7 * max_obj_logit + 0.3 * global_logit
                video_logits.append(final_frame_logit)
            else:
                video_logits.append(global_logit)

            # h_all_in = h_all_out.copy()
            # h_all_in = self.soft_attention(h_all_in)
            # h_all_in_cor = h_all_out_cor.copy()
            # h_all_in_cor = self.soft_attention_cor(h_all_in_cor)
            h_all_in_raw = h_all_out.copy()
            h_attn = self.soft_attention(h_all_in_raw)
            h_all_in = {}
            for key in h_all_in_raw:
                if key in h_attn:
                    h_all_in[key] = 0.5 * h_all_in_raw[key] + 0.5 * h_attn[key]
                else:
                    h_all_in[key] = h_all_in_raw[key]
            h_all_in_cor_raw = h_all_out_cor.copy()
            h_attn_cor = self.soft_attention_cor(h_all_in_cor_raw)
            
            h_all_in_cor = {}
            for key in h_all_in_cor_raw:
                if key in h_attn_cor:
                    h_all_in_cor[key] = 0.5 * h_all_in_cor_raw[key] + 0.5 * h_attn_cor[key]
                else:
                    h_all_in_cor[key] = h_all_in_cor_raw[key]
        video_logits_tensor = torch.stack(video_logits, dim=0).unsqueeze(0)  # Shape: (1, T, 2)
        return losses, all_outputs, all_labels, video_logits_tensor

class AMNet(nn.Module):
    """
    Original RiskyObject from https://github.com/monjurulkarim/risky_object/blob/final/models/model.py
    """
    def __init__(self, x_dim, h_dim, n_frames=100, fps=30.0):
        super(AMNet, self).__init__()
        self.x_dim = x_dim
        self.h_dim = h_dim
        self.fps = fps
        self.n_frames = n_frames
        self.n_layers = 2
        self.phi_x = nn.Sequential(
            nn.Linear(x_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, h_dim),
            nn.ReLU()
        )

        self.n_layers_cor = 1
        self.h_dim_cor = 32
        self.gru_net = GRUNet(h_dim+h_dim, h_dim, 2, self.n_layers, self.h_dim_cor)
        self.weight = torch.Tensor([0.5, 1]).cuda()  

        self.gru_net_cor = CorGRU(4, self.h_dim_cor, self.n_layers_cor)
        self.soft_attention = SpatialAttention(h_dim)
        self.soft_attention_cor = SpatialAttention(self.h_dim_cor)
        self.ce_loss = torch.nn.CrossEntropyLoss(weight=self.weight, reduction='mean')

    def forward(self, x, y, toa, flow, hidden_in=None, testing=False):
        """
        :param x (batchsize, nFrames, 1+maxBox, Xdim)
        :param y (batchsize, nFrames, maxBox, 6)
        :toa (batchsize, 1)
        """
        losses = {'cross_entropy': 0}
        h = Variable(torch.zeros(self.n_layers, x.size(0),  self.h_dim))
        h = h.to(x.device)
        h_all_in = {}
        h_all_out = {}

        h_all_in_cor = {}
        h_all_out_cor = {}

        all_outputs = []
        all_labels = []
        video_logits = []

        for t in range(x.size(1)):
            inp = flow[:, t]  # 1 x 31 x 2048
            x_val = self.phi_x(inp)  
            img_embed = x_val[:, 0, :].unsqueeze(1)  
            img_embed = img_embed.repeat(1, 30, 1)  
            obj_embed = x_val[:, 1:, :]   
            x_t = torch.cat([obj_embed, img_embed], dim=-1)  # 1 x 30 x 512

            h_all_out = {}
            h_all_out_cor = {}
            h_all_out_flow = {}
            frame_outputs = []
            frame_labels = []
            frame_logits = []
            
            for bbox in range(30):
                if y[0][t][bbox][0] == 0:  
                    continue
                else:
                    track_id = str(y[0][t][bbox][0].cpu().detach().numpy())
                    if track_id in h_all_in:
                        unnormalized_cor = y[0][t][bbox]  
                        norm_cor = torch.tensor([
                            unnormalized_cor[1]/1080, 
                            unnormalized_cor[2]/720, 
                            unnormalized_cor[3]/1080, 
                            unnormalized_cor[4]/720
                        ], dtype=torch.float32, device=x.device)

                        norm_cor = norm_cor.unsqueeze(0).unsqueeze(0) # 1 x 1 x 4

                        h_in_cor = h_all_in_cor[track_id]
                        output_cor, h_out_cor = self.gru_net_cor(norm_cor, h_in_cor)
                        h_all_out_cor[track_id] = h_out_cor

                        h_in = h_all_in[track_id]  
                        x_obj = x_t[0][bbox].unsqueeze(0).unsqueeze(0)  # 1 x 1 x 512

                        output, h_out = self.gru_net(x_obj, h_in, output_cor)  
                        frame_logits.append(output.view(-1))
                        target = y[0][t][bbox][5].to(torch.long)
                        target = torch.as_tensor([target], device=torch.device('cuda'))

                        loss = self.ce_loss(output, target)
                        losses['cross_entropy'] += loss
                        frame_outputs.append(output.detach().cpu().numpy())
                        frame_labels.append(y[0][t][bbox][5].detach().cpu().numpy())
                        h_all_out[track_id] = h_out  

                    else:  # If object was not found in the previous frame
                        unnormalized_cor = y[0][t][bbox]  
                        norm_cor = torch.tensor([
                            unnormalized_cor[1]/1080, 
                            unnormalized_cor[2]/720, 
                            unnormalized_cor[3]/1080, 
                            unnormalized_cor[4]/720
                        ], dtype=torch.float32, device=x.device)

                        norm_cor = norm_cor.unsqueeze(0).unsqueeze(0)

                        h_in_cor = Variable(torch.zeros(self.n_layers_cor, x.size(0),  self.h_dim_cor)).to(x.device)
                        output_cor, h_out_cor = self.gru_net_cor(norm_cor, h_in_cor)
                        
                        h_in = Variable(torch.zeros(self.n_layers, x.size(0),  self.h_dim)).to(x.device)  
                        x_obj = x_t[0][bbox].unsqueeze(0).unsqueeze(0)  

                        output, h_out = self.gru_net(x_obj, h_in, output_cor)  
                        frame_logits.append(output.view(-1))
                        
                        target = y[0][t][bbox][5].to(torch.long)
                        target = torch.as_tensor([target], device=torch.device('cuda'))
                        loss = self.ce_loss(output, target)
                        losses['cross_entropy'] += loss
                        frame_outputs.append(output.detach().cpu().numpy())
                        frame_labels.append(y[0][t][bbox][5].detach().cpu().numpy())
                        h_all_out[track_id] = h_out  
                        h_all_out_cor[track_id] = h_out_cor

            all_outputs.append(frame_outputs)
            all_labels.append(frame_labels)
            if len(frame_logits) > 0:
                stacked_logits = torch.stack(frame_logits)
                max_idx = torch.argmax(stacked_logits[:, 1])
                chosen_frame_logit = stacked_logits[max_idx]
                video_logits.append(chosen_frame_logit)
            else:
                default_logit = torch.tensor([2.0, -2.0], device=x.device, dtype=torch.float32)
                video_logits.append(default_logit)

            h_all_in = h_all_out.copy()
            h_all_in = self.soft_attention(h_all_in)

            h_all_in_cor = h_all_out_cor.copy()
            h_all_in_cor = self.soft_attention_cor(h_all_in_cor)
        video_logits_tensor = torch.stack(video_logits, dim=0).unsqueeze(0)
        return losses, all_outputs, all_labels, video_logits_tensor