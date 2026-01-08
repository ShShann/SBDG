from torch import nn
import torch

def laplacian_(A, ltype='laplac1'):
    v = torch.sum(A, dim=1) # [n, n] -> [n]
    if ltype == 'laplac1':
        v_inv = 1 / v
        I = torch.eye(A.shape[0]).to(A.device)
        D_inv = torch.diag(v_inv)
        return I-D_inv @ A
    elif ltype == 'laplac2':
        D = torch.diag(v)
        return D - A
    elif ltype == 'laplac3':
        v_sqrt = 1 / torch.sqrt(v)
        D_sqrt = torch.diag(v_sqrt)
        I = torch.eye(A.shape[1]).to(A.device)
        return I - D_sqrt @ A @ D_sqrt

class SPA(nn.Module):
    def __init__(self, args):
        super(SPA, self).__init__()
        self.sigma = args.sigma
        
    def _similarity(self, x, mode='euclidean'):
        if mode == 'cos':
            x_norm = x / (x.norm(dim=1, keepdim=True)+1e-8)
            sim_matrix = torch.mm(x_norm, x_norm.t())
        else:
            dist_matrix = ((x.unsqueeze(0) - x.unsqueeze(1)) ** 2).sum(2)
            sim_matrix = torch.exp(-dist_matrix / self.sigma)
        return sim_matrix
    
    def forward(self, **kwargs):
        z_s, z_t = kwargs['f2_s'], kwargs['f2_t']
        similarity_s = self._similarity(z_s, 'euclidean')
        similarity_t = self._similarity(z_t, 'euclidean')
        laplacian_s = laplacian_(similarity_s, 'laplac1')
        laplacian_t = laplacian_(similarity_t, 'laplac1')
        return torch.norm(laplacian_s @ z_s - laplacian_t @ z_s, dim=1).mean() + torch.norm(laplacian_s @ z_t - laplacian_t @ z_t, dim=1).mean()
