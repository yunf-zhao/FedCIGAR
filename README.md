# FedCIGAR

This repository is the official implementation of "[FedCIGAR: A Personalized Reconstruction Approach for Federated Graph-level Anomaly Detection](https://arxiv.org/abs/2605.09428)", accepted by IJCAI 2026.

<img width="1173" height="630" alt="pipeline" src="https://github.com/user-attachments/assets/d5b54afd-a6d7-4149-a445-92b72e43d492" />


# Setup

```bash
conda create -n FedCIGAR python=3.8.20 -y
conda activate FedCIGAR

pip install torch==1.12.1 --index-url https://download.pytorch.org/whl/cu116

export PYG_WHL=https://data.pyg.org/whl/torch-1.12.0+cu116.html

pip install torch-scatter==2.0.9 -f $PYG_WHL
pip install torch-sparse==0.6.14 -f $PYG_WHL
pip install torch-cluster==1.6.0 -f $PYG_WHL
pip install torch-geometric==2.1.0.post

pip install scipy
pip install numpy
pip install networkx
pip install pandas
pip install dtaidistance
```

# Usage

FedCIGAR supports both single-dataset and multi-dataset settings. Run the corresponding script with the desired dataset or dataset group.

## Single-Dataset Setting

Available datasets: `MUTAG`, `IMDB-BINARY`, `AIDS`, and `DD`.

For instance:

```bash
python FedCIGAR_oneDS.py --datasets MUTAG
```

## Multi-Dataset Setting

Available dataset groups: `molecules`, `small`, `biochem`, and `mix`.

For instance:

```bash
python FedCIGAR_multiDS.py --datasets molecules
```

# Cite

If you compare with, build on, or use aspects of this work, please cite the following:

```bibtex
@inproceedings{zhao2026fedcigar,
  title={FedCIGAR: A Personalized Reconstruction Approach for Federated Graph-level Anomaly Detection},
  author={Zhao, Yunfeng and Liu, Yixin and Chen, Qingfeng and Li, Shiyuan and Tan, Yue and Pan, Shirui},
  booktitle={International Joint Conference on Artificial Intelligence},
  year={2026}
}
```
