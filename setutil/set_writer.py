import os
from tensorboardX import SummaryWriter
def set_writer(args, mode):
    Dataset_name = args.measured_dataset+'_train_'+args.src
    if mode == 'SBDG':
        loss_item = []
        for ind, loss in enumerate(args.da_loss):
            loss_item.append(loss)
            loss_item.append('w{}'.format(args.weight[ind]))
        method_name = mode + '_{}_{}_{}_{}'.format(args.simulated_dataset, args.domain_names, args.net_name, '_'.join(loss_item))
    
    writer_path = os.path.join('Log_Tensorboard', Dataset_name, method_name, str(args.seed))
    writer = SummaryWriter(logdir=writer_path)
    return writer, writer_path
    