import torch
import torch.nn.functional as F
import os
from setutil.set_data_loader import *
from setutil.set_param import *
from setutil.set_seed import *
from setutil.set_writer import *
from setutil.set_transform import set_transform
from model.SBDG import SBDG
from setutil.meter import AverageMeter
from model.network_util import loss_factory
from model.network_util.mkmmd import MKMMD_loss, CMKMMD_loss
from model.network_util.SPA import SPA


if __name__ == '__main__':
    args, measured_data_root, simulated_data_root = get_args()
    device = torch.device('cuda:0')
    set_seed(args.seed)
    writer, writer_path = set_writer(args, 'SBDG')
    transform_measured, transform_simulated = set_transform(args)
    src_train_loader, tar_test_loader_dict = load_measured_data(measured_data_root, args.src, args.tar_names, args.batch_size, transform_measured, transform_measured, device)
    
    simulated_train_loader = load_simulated_data(simulated_data_root, args.domain_names, args.batch_size, transform_simulated)
    simulated_train_loader = ForeverDataIterator(simulated_train_loader, device)
    num_classes_mea, num_classes_sim = len(src_train_loader.data_loader.dataset.classes), len(simulated_train_loader.data_loader.dataset.classes)
    num_domains = len(args.domain_names.split('-'))
    da_loss_list = [eval(f"{loss_factory.loss_factory_dict[i]}(args)") for i in args.da_loss]
    net = SBDG(args, num_classes_mea=num_classes_mea, num_classes_sim=num_classes_sim, num_domains=num_domains, da_loss_list=da_loss_list).to(device)
    if args.optim=='adam':
        optimizer = torch.optim.Adam(net.get_parameters_measured(), lr=args.lr, weight_decay=args.decay)
    elif args.optim=='sgd':
        optimizer = torch.optim.SGD(net.get_parameters_measured(), lr=args.lr, momentum=args.momentum, weight_decay=args.decay, nesterov=True)
        
    best_acc = 0
    best_acc_dict = {tar_name: 0 for tar_name, _ in tar_test_loader_dict.items()}
    total_clf_loss, total_loss, total_correct = AverageMeter(), AverageMeter(), AverageMeter()
    total_da_loss_simulated_list = [AverageMeter('') for _ in args.da_loss]
    for iter in range(1, args.total_iter+1):
        net.train()
        src_data, src_label = next(src_train_loader)
        align_data_list, align_label = next(simulated_train_loader)
        optimizer.zero_grad()
        src_pred, da_loss_simulated_list = net(src_data, align_data_list, align_label, bn_training=True)
        clf_loss = F.nll_loss(F.log_softmax(src_pred, dim=1), src_label)
        da_loss_simulated = sum([weight*da_loss for weight, da_loss in zip(args.weight, da_loss_simulated_list)])
        loss = clf_loss + da_loss_simulated
        loss.backward()
        optimizer.step()
        preds = src_pred.data.max(1, keepdim=True)[1]
        correct = (preds.eq(src_label.data.view_as(preds)).sum()) / src_pred.size(0)
        
        total_clf_loss.update(clf_loss.item(), src_pred.size(0))
        for ind in range(len(args.da_loss)):
            total_da_loss_simulated_list[ind].update(da_loss_simulated_list[ind].item(), src_pred.size(0))
            
        total_loss.update(loss.item(), src_pred.size(0))
        total_correct.update(correct.item(), src_pred.size(0))
        
        if iter % args.print_freq == 0:
            print('\niter: %d' % iter)
            print('Train: cls_loss: {:.6f}, da_loss_simulated: {:.6f}, total_loss: {:.6f}, accuracy: {:.2f}%'.format(total_clf_loss.avg, sum([i.avg for i in total_da_loss_simulated_list]), total_loss.avg, total_correct.avg))
            
            writer.add_scalar('Train/learning_rate', optimizer.state_dict()['param_groups'][0]['lr'], iter)
            writer.add_scalar('Train/total_loss', total_loss.avg, iter)
            writer.add_scalar('Train/total_clf_loss', total_clf_loss.avg, iter)
            for ind, loss_name in enumerate(args.da_loss):
                    writer.add_scalar('Train/{}_simulated'.format(loss_name), total_da_loss_simulated_list[ind].avg, iter)
            writer.add_scalar('Train/accuracy', total_correct.avg, iter)
            map(lambda x:x.reset, [total_clf_loss, total_loss, total_correct]+total_da_loss_simulated_list)
                
        if iter % args.val_freq == 0:
            print('\niter: %d' % iter)
            net.eval()
            total_clf_loss_test_dict, total_correct_test_dict = {tar_name: AverageMeter() for tar_name, _ in tar_test_loader_dict.items()}, {tar_name: AverageMeter() for tar_name, _ in tar_test_loader_dict.items()}
            avg_total_clf_loss_test, avg_total_correct_test = AverageMeter(), AverageMeter()
            
            with torch.no_grad():
                for tar_name, tar_test_loader in tar_test_loader_dict.items():
                    for inputs, targets in tar_test_loader:
                        inputs, targets = inputs.to(device), targets.to(device)
                        outputs = net.predict_measured(inputs)
                        clf_loss = F.nll_loss(F.log_softmax(outputs, dim=1), targets)
                        _, preds = outputs.max(1)
                        correct = (preds.eq(targets.data.view_as(preds)).cpu().sum()) / preds.size(0)
                        total_clf_loss_test_dict[tar_name].update(clf_loss.item(), preds.size(0))
                        total_correct_test_dict[tar_name].update(correct.item(), preds.size(0))
                    avg_total_clf_loss_test.update(total_clf_loss_test_dict[tar_name].avg, 1)
                    avg_total_correct_test.update(total_correct_test_dict[tar_name].avg, 1)
            
            print('Test: avg_cls_loss: {:.6f}, avg_accuracy:{:.6f}'.format(avg_total_clf_loss_test.avg, avg_total_correct_test.avg))
            for tar_name, _ in tar_test_loader_dict.items():
                if total_correct_test_dict[tar_name].avg > best_acc_dict[tar_name]:
                    best_acc_dict[tar_name] = total_correct_test_dict[tar_name].avg
                writer.add_scalar('Test/accuracy_{}'.format(tar_name), total_correct_test_dict[tar_name].avg, iter)
                writer.add_scalar('Test/cls_loss_{}'.format(tar_name), total_clf_loss_test_dict[tar_name].avg, iter)
                writer.add_scalar('Test/Best_accuracy_{}'.format(tar_name), best_acc_dict[tar_name], iter)
            writer.add_scalar('Test/accuracy_avg', avg_total_correct_test.avg, iter)
            writer.add_scalar('Test/cls_loss_avg', avg_total_clf_loss_test.avg, iter)
            
            if avg_total_correct_test.avg > best_acc:
                best_acc = avg_total_correct_test.avg
                torch.save(net.state_dict(), os.path.join(writer_path, 'ckpt_best.pth'))
            torch.save(net.state_dict(), os.path.join(writer_path, 'ckpt_last.pth'))
            print('best acc: {}'.format(best_acc))
            writer.add_scalar('Test/Best_accuracy', best_acc, iter)
            
    writer.close()
    
    
    
    
    