import torch.nn as nn

def weigth_init(m):
    if isinstance(m, nn.Conv2d):
        nn.init.xavier_uniform_(m.weight.data)
        try:
            nn.init.constant_(m.bias.data,0.1)
        except:
            pass
    elif isinstance(m, nn.BatchNorm2d):
        m.weight.data.fill_(1)
        try:
            m.bias.data.zero_()
        except:
            pass
    elif isinstance(m, nn.Linear):
        m.weight.data.normal_(0,0.01)
        try:
            m.bias.data.zero_()
        except:
            pass