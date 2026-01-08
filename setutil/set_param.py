import argparse

def get_args():
    root_path_dict = {
        'EOC1-depression':r'/media/hqs/DED4D7F2D4D7CB43/data/MSAR_EOC/EOC-1/3_class/jpg/fdf8',
        'SarSim-depression':r'/media/hqs/DED4D7F2D4D7CB43/data/SAR_Simulated/SarSIM_7class/EOC-dep/fdf8',
        
    }
    parser = argparse.ArgumentParser()
    parser.add_argument('--measured_dataset', type=str, default='EOC1-depression')
    parser.add_argument('--simulated_dataset', type=str, default='SarSim-depression') ## Fasterm ## Sarsim
    parser.add_argument('--src', type=str, default='17')
    parser.add_argument('--tar_names', type=str, default='15-30-45')
    parser.add_argument('--domain_names', type=str, default='10-20-30-40-50-60')
    parser.add_argument('--img_size', type=int, default=100)
    parser.add_argument('--net_name', type=str, default='net_4conv2fc') 
    parser.add_argument('--DG_mode', type=str, default='ova') 
    parser.add_argument('--feature_dim', type=int, default=128)
    parser.add_argument('--seed', type=int, default=2022)
    parser.add_argument('--total_iter', type=int, default=6000)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--decay', type=float, default=5e-4)
    parser.add_argument('--optim', type=str, default='sgd')
    parser.add_argument('--print_freq', type=int, default=5)
    parser.add_argument('--val_freq', type=int, default=5)   
    parser.add_argument('--da_loss', type=str, nargs='+', default='mkmmd')
    parser.add_argument('--weight', type=float, nargs='+', default=1) ### TDDA loss weight
    parser.add_argument('--sigma', type=float, default=1)
    
    args = parser.parse_args()
    return args, root_path_dict[args.measured_dataset], root_path_dict[args.simulated_dataset]
    
