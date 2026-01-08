import torchvision.transforms as transformes

def set_transform(args):
    mean_mea, std_mea = [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]
    transform_measured = transformes.Compose([transformes.CenterCrop((args.img_size, args.img_size)),
                                            transformes.ToTensor(),transformes.Normalize(mean=mean_mea, std=std_mea)])
    transform_simulated = transformes.Compose([transformes.CenterCrop((args.img_size, args.img_size)),
                                            transformes.ToTensor(),transformes.Normalize(mean=mean_mea, std=std_mea)])
    return transform_measured, transform_simulated

