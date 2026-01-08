from typing import Optional, Sequence
import torch
import torch.nn as nn

class GaussianKernel(nn.Module):

    def __init__(self, sigma: Optional[float] = None, track_running_stats: Optional[bool] = True,
                 alpha: Optional[float] = 1.):
        super(GaussianKernel, self).__init__()
        assert track_running_stats or sigma is not None
        self.sigma_square = torch.tensor(sigma * sigma) if sigma is not None else None
        self.track_running_stats = track_running_stats
        self.alpha = alpha
    def forward(self, X: torch.Tensor) -> torch.Tensor:
        l2_distance_square = ((X.unsqueeze(0) - X.unsqueeze(1)) ** 2).sum(2)
        if self.track_running_stats:
            self.sigma_square = self.alpha * torch.mean(l2_distance_square.detach())
        return torch.exp(-l2_distance_square / (2 * self.sigma_square))

class MKMMD_loss(nn.Module):
    def __init__(self, args, linear: Optional[bool] = False):
        super(MKMMD_loss, self).__init__()
        self.kernels = [GaussianKernel(alpha=2 ** k) for k in range(-3, 2)]
        self.index_matrix = None
        self.linear = linear
    def forward(self, **kwargs) -> torch.Tensor:
        z_s, z_t = kwargs['f2_s'], kwargs['f2_t']
        features = torch.cat([z_s, z_t], dim=0)
        batch_size = int(z_s.size(0))
        self.index_matrix = _update_index_matrix(batch_size, self.index_matrix, self.linear).to(z_s.device)
        kernel_matrix = sum([kernel(features) for kernel in self.kernels])  # Add up the matrix of each kernel
        loss = (kernel_matrix * self.index_matrix).sum()
        return loss

class CMKMMD_loss(nn.Module):
    def __init__(self, linear: Optional[bool] = False):
        super(CMKMMD_loss, self).__init__()
        self.kernels = [GaussianKernel(alpha=2 ** k) for k in range(-3, 2)]
        self.index_matrix = None
        self.linear = linear
    def forward(self, **kwargs) -> torch.Tensor:
        z_s, z_t = kwargs['f2_s'], kwargs['f2_t']
        label_s, label_t = kwargs['y2_s'], kwargs['y2_t']
        label_s_np, label_t_np = label_s.cpu().data.numpy(), label_t.cpu().data.numpy()
        classes = list(set(label_s_np) & set(label_t_np))
        loss = torch.Tensor([0]).to(z_s.device)
        feature = torch.cat([z_s, z_t], dim=0)
        kernel_matrix = sum([kernel(feature) for kernel in self.kernels])
        for ci in classes:
            assert (label_s==ci).equal(label_t==ci)
            z_s_ci, z_t_ci = z_s[label_s==ci], z_t[label_t==ci]
            batch_size_ci = int(z_s_ci.size(0))
            if batch_size_ci <=2:
                continue
            index_matrix_ci = _update_index_matrix(batch_size_ci, self.index_matrix, self.linear).to(z_s.device)
            kernel_matrix_ci = kernel_matrix[torch.cat([label_s==ci, label_t==ci])][:, torch.cat([label_s==ci, label_t==ci])]
            loss += (kernel_matrix_ci * index_matrix_ci).sum()
        return loss / len(classes)

def _update_index_matrix(batch_size: int, index_matrix: Optional[torch.Tensor] = None,
                         linear: Optional[bool] = True) -> torch.Tensor:
    if index_matrix is None or index_matrix.size(0) != batch_size * 2:
        index_matrix = torch.zeros(2 * batch_size, 2 * batch_size)
        if linear:
            for i in range(batch_size):
                s1, s2 = i, (i + 1) % batch_size
                t1, t2 = s1 + batch_size, s2 + batch_size
                index_matrix[s1, s2] = 1. / float(batch_size)
                index_matrix[t1, t2] = 1. / float(batch_size)
                index_matrix[s1, t2] = -1. / float(batch_size)
                index_matrix[s2, t1] = -1. / float(batch_size)
        else:
            for i in range(batch_size):
                for j in range(batch_size):
                    index_matrix[i][j] = 1. / float(batch_size * (batch_size - 1))
                    index_matrix[i + batch_size][j + batch_size] = 1. / float(batch_size * (batch_size - 1))
            for i in range(batch_size):
                for j in range(batch_size):
                    index_matrix[i][j + batch_size] = -1. / float(batch_size * batch_size)
                    index_matrix[i + batch_size][j] = -1. / float(batch_size * batch_size)
    return index_matrix