import torch
import torch.nn as nn

def get_feature_config(feature_dim):
    return [
        ('conv2d', [16, 3, 5, 5, 1, 0]),
        ('bn', [16]),
        ('relu', [True]),
        ('max_pool2d', [2, 2, 0]),
        ('conv2d', [32, 16, 5, 5, 1, 0]),
        ('bn', [32]),
        ('relu', [True]),
        ('max_pool2d', [2, 2, 0]),
        ('conv2d', [64, 32, 5, 5, 1, 0]),
        ('bn', [64]),
        ('relu', [True]),
        ('max_pool2d', [2, 2, 0]),
        ('conv2d', [128, 64, 5, 5, 1, 0]),
        ('bn', [128]),
        ('relu', [True]),
        # ('dropout2d', [True]),
        ('max_pool2d', [2, 2, 0]),
        ('flatten', []),
        ('linear', [feature_dim, 512]),
        ('bn', [feature_dim]),
        ('relu', [True]),
    ]

def get_cls_config(feature_dim, num_class):
    return [
        ('linear', [num_class, feature_dim])
    ]

class p3net(nn.Module):
    def __init__(self, feature_dim=128):
        super(p3net, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, 5)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu1 = nn.ReLU(inplace=True)
        self.max_pool1 = nn.MaxPool2d(2)

        self.conv2 = nn.Conv2d(16, 32, 5)
        self.bn2 = nn.BatchNorm2d(32)
        self.relu2 = nn.ReLU(inplace=True)
        self.max_pool2 = nn.MaxPool2d(2)

        self.conv3 = nn.Conv2d(32, 64, 5)
        self.bn3 = nn.BatchNorm2d(64)
        self.relu3 = nn.ReLU(inplace=True)
        self.max_pool3 = nn.MaxPool2d(2)

        self.conv4 = nn.Conv2d(64, 128, 5)
        self.bn4 = nn.BatchNorm2d(128)
        self.relu4 = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout2d(0.5)
        self.max_pool4 = nn.MaxPool2d(2)

        self.flat4 = nn.Flatten()
        
        self.fc5 = nn.Linear(4*4*128, feature_dim)
        self.bn5 = nn.BatchNorm1d(feature_dim)
        self.relu5 = nn.ReLU(inplace=True)
        
        self.feature_dim = feature_dim

    def forward(self, x):
        s = self.conv1(x)
        s = self.bn1(s)
        s = self.relu1(s)
        s = self.max_pool1(s)

        s = self.conv2(s)
        s = self.bn2(s)
        s = self.relu2(s)
        s = self.max_pool2(s)

        s = self.conv3(s)
        s = self.bn3(s)
        s = self.relu3(s)
        s = self.max_pool3(s)

        s = self.conv4(s)
        s = self.bn4(s)
        s = self.relu4(s)
        s = self.dropout(s)
        s = self.max_pool4(s)

        s4 = self.flat4(s)
        
        s = self.fc5(s4)
        s = self.bn5(s)
        s5 = self.relu5(s)
        adaptation_layers = [s5]
        return s5, adaptation_layers
