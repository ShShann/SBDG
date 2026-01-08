## Simulation-Bridged Domain Generalization for Robust SAR ATR under Extended Operation Conditions

This code and our data are licensed for non-commerical research purpose only.

### Introduction

Synthetic Aperture Radar (SAR) Automatic Target Recognition (ATR) suffers significant performance degradation under Extended Operating Conditions (EOCs) due to the substantial distributional shift between training and testing domains. While recent domain adaptation approaches leveraging electromagnetic simulation have shown promise in bridging this gap, they inherently rely on access to known target domain during training. This target-dependency limits their applicability in real-world scenarios where operational conditions are unknown or dynamic. To transcend this limitation, this paper proposes a novel Simulation-Bridged Domain Generalization (SBDG) framework. Our approach is grounded in a theoretical derivation of the generalization error bound specifically for this simulation-bridged paradigm. By leveraging the inherent flexibility of electromagnetic simulation, we construct multiple diverse target domains, enabling the model to distill domain-invariant representations that generalize to unseen domains. Specifically, we design a dual-constraint alignment strategy to ensure discriminative and structural generalization. First, a joint distribution alignment mechanism based on conditional maximum mean discrepancy is introduced to strictly enforce class-level discriminability across heterogeneous simulation domains. Second, from a graph signal processing perspective, we propose a structure-preserving constraint that aligns the affinity matrices of different domains, ensuring the consistency of topological relationships among samples. Validation on four challenging EOC configurations of the MSTAR vehicle dataset confirms that our framework effectively filters out domain-specific interference, consistently surpassing current state-of-the-art methods. Further qualitative analysis using T-SNE visualizations and saliency maps verifies that the learned features are both robust and causally grounded.

![Framework](figs/1.png)

### Requirements

The code is built with the following libraries:

- Python 3.7 or higher
- CUDA 11.1 or higher
- [PyTorch](https://pytorch.org/) 1.8 or higher
- [scipy](https://www.scipy.org/)

### Data

Our dataset is constructed from the MSTAR and SarSIM. Please refer to [here](https://ieeexplore.ieee.org/abstract/document/7968358) for more information about original datasets. The processed dataset can be downloaded from our previous work [SA<sup>2</sup>FA](https://github.com/ShShann/SA2FA-MAO).

### Training

Change training configuration and data configuration.

Run the training script for recognition across depression angle variation:
```
python SBDG_train.py --measured_dataset EOC1-depression --simulated_dataset SarSim-depression --src 17 --tar_names 15-30-45 --domain_names 17-25-30-40-45 --lr 0.001 --total_iter 6000 --batch_size 32 --net_name net_4conv2fc --DG_mode ova --da_loss mkmmd cmkmmd spa --sigma 1 --weight 1 0.5 5 --print_freq 10 --val_freq 10 --seed 2021
```

### Contact
For any questions, please contact me via e-mail: heqishan15@163.com

