import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn as nn
from model.network.learner import Learner
from model.network import p3net
from model.network_util.init_weight import weigth_init

class SBDG(nn.Module):

    def __init__(self, args, num_classes_mea=3, num_classes_sim=7, num_domains=None, da_loss_list=None):
        super(SBDG, self).__init__()
        self.args = args
        self.num_domains = num_domains
        self.feature_dim = args.feature_dim
        self.backbone = args.net_name
        self.indices = self.make_indices()
        self.da_loss_list = da_loss_list
        self.len_indices = len(self.indices)
        self.len_da_loss = len(args.da_loss)
        print('DG mode: {}'.format(self.args.DG_mode))
        print('src: {} domain_names:{} DG indices: {}'.format(self.args.src, self.args.domain_names, self.indices))
            
        if self.backbone == 'net_4conv2fc':
            self.feature_layers = Learner(p3net.get_feature_config(self.feature_dim))
            self.cls_layers_mea = Learner(p3net.get_cls_config(self.feature_dim, num_classes_mea))
            self.cls_layers_sim = Learner(p3net.get_cls_config(self.feature_dim, num_classes_sim))
        self.apply(weigth_init)
    
    def make_indices(self):
        domain_name_list = self.args.domain_names.split('-')
        src_name = self.args.src
        if self.args.DG_mode == 'ova':
            if src_name in domain_name_list:
                i = domain_name_list.index(src_name)
                indices = [[i, j] for j in range(len(domain_name_list)) if i!=j] 
        elif self.args.DG_mode == 'ava':
            indices = [[i, j] for i in range(len(domain_name_list)) for j in range(len(domain_name_list)) if i!=j] 
        return indices
    
    def forward(self, x1, x2_list, y2, bn_training=True):
        batch_size = int(x1.size(0))
        x2 = torch.cat(x2_list, dim=0)
        x = torch.cat((x1, x2), dim=0)
        f = self.feature_layers(x, bn_training=bn_training)
        y = self.cls_layers_mea(f[:batch_size], bn_training=bn_training)
        
        f_list = f[batch_size:].chunk(self.num_domains, dim=0)
        da_loss_list = []
        for p in self.indices:
            i, j = p[0], p[1]
            da_loss_list.append(self._da_loss(f2_s=f_list[i], f2_t=f_list[j], y2_s=y2, y2_t=y2))
        da_loss_list = [sum([da_loss[i] for da_loss in da_loss_list]) for i in range(self.len_da_loss)]
        return y, da_loss_list

    def _da_loss(self, f2_s, f2_t, y2_s, y2_t):
        loss_list = []
        for da_loss in self.da_loss_list:
            loss_list.append(da_loss(f2_s=f2_s, f2_t=f2_t, y2_s=y2_s, y2_t=y2_t))
        return loss_list
    
    def get_parameters_measured(self):
        return [{"params": self.feature_layers.parameters()},
                {"params": self.cls_layers_mea.parameters()}]
        
    def get_parameters_simulated(self):
        return [{"params": self.feature_layers.parameters()},
                {"params": self.cls_layers_sim.parameters()}]
        
    def predict_measured(self, x):
        f = self.feature_layers(x, bn_training=False)
        y = self.cls_layers_mea(f, bn_training=False)
        return y
