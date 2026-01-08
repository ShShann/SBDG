import torch
from torchvision import datasets
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from setutil.aligned_dataset import AlignedDataset
import cv2
import numpy as np

def load_training(root_path, dir, batch_size, transform, kwargs):
    data = datasets.ImageFolder(root=os.path.join(root_path, dir), transform=transform)
    train_loader = torch.utils.data.DataLoader(data, batch_size=batch_size, shuffle=True, drop_last=True, **kwargs)
    return train_loader

def load_testing(root_path, dir, batch_size, transform, kwargs):
    data = datasets.ImageFolder(root=os.path.join(root_path, dir), transform=transform)
    test_loader = torch.utils.data.DataLoader(data, batch_size=batch_size, shuffle=False, **kwargs)
    return test_loader

def load_measured_data(root_path, src, tar_names, batch_size, transform_train, transform_test, device):
    kwargs = {'num_workers': 1, 'pin_memory': True}
    loader_src = load_training(root_path, src, batch_size, transform_train, kwargs)
    
    loader_tar_test_dict = {}
    tar_names_list = tar_names.split('-')
    for tar in tar_names_list:
        loader_tar_test_dict[tar] = load_testing(root_path, tar, batch_size, transform_test, kwargs)
    
    return ForeverDataIterator(loader_src, device), loader_tar_test_dict

def make_simulated_dataset(data_root, domain_names):
    domain_list = domain_names.split('-')
    data_root_list = [os.path.join(data_root, i) for i in domain_list]
    for type in os.listdir(data_root_list[0]):
        os.makedirs(os.path.join(data_root, '-'.join(domain_list), type), exist_ok=True)

        for image_0_fname in os.listdir(os.path.join(data_root_list[0], type)):
            image_fname_list = [image_0_fname.split('_') for _ in range(len(domain_list))]
            for ind, fname in enumerate(image_fname_list):
                fname[2] = domain_list[ind]
            image_fname_list = ['_'.join(i) for i in image_fname_list]
            image_path_list = [os.path.join(data_root_list[ind], type, image_fname_list[ind]) for ind in range(len(domain_list))]
            image_list = [cv2.imread(image_path, 1) for image_path in image_path_list]
            image_new_data = np.concatenate(image_list, axis=1)
            cv2.imwrite(os.path.join(data_root, '-'.join(domain_list), type, image_0_fname), image_new_data)

def load_simulated_data(root_path, domain_names, batch_size, transform_train, args=None):
    if not os.path.exists(os.path.join(root_path, domain_names)):
        print('Simualted Dataset not existed, Generating ...')
        make_simulated_dataset(root_path, domain_names)
    else:
        print('Simualted Dataset existed')
    kwargs = {'num_workers': 1, 'pin_memory': True}
    simulated_trainset = AlignedDataset(root_dir=os.path.join(root_path, domain_names), transform=transform_train)
    simulated_train_loader = torch.utils.data.DataLoader(simulated_trainset, batch_size=batch_size, shuffle=True, drop_last=True, **kwargs)
    return simulated_train_loader

def send_to_device(tensor, device):
    if isinstance(tensor, (list, tuple)):
        return type(tensor)(send_to_device(t, device) for t in tensor)
    elif isinstance(tensor, dict):
        return type(tensor)({k: send_to_device(v, device) for k, v in tensor.items()})
    elif not hasattr(tensor, "to"):
        return tensor
    return tensor.to(device)

class ForeverDataIterator:
    def __init__(self, data_loader, device=None):
        self.data_loader = data_loader
        self.iter = iter(self.data_loader)
        self.device = device
    def __next__(self):
        try:
            data = next(self.iter)
            if self.device is not None:
                data = send_to_device(data, self.device)
        except StopIteration:
            self.iter = iter(self.data_loader)
            data = next(self.iter)
            if self.device is not None:
                data = send_to_device(data, self.device)
        return data

    def __len__(self):
        return len(self.data_loader)

