# dharmesh-repo

## Environment setup

The following is for my CUDA version of 12.6.
```
conda create -n tda python=3.11
# need to compile trak custom cuda kernel for projections
conda install nvidia::cuda-toolkit=12.6
conda install numpy scipy matplotlib jupyterlab jupyter_console scikit-learn
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install traker[fast]
pip install kronfluence
pip install transformers evaluate datasets
```

### Setup on RAIDEN (Dharmesh's GPU cluster)

```
conda create -n tda python=3.11
conda install -c conda-forge cudatoolkit=11.8 cudnn
conda install numpy scipy matplotlib jupyterlab jupyter_console scikit-learn
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install traker[fast]
pip install kronfluence
pip install transformers evaluate datasets
```

- GPU container: `nvcr-cuda-11.8.0-ubuntu20.04`
- Initialize environment variables: `. /fefs/opt/dgx/env_set/nvcr-cuda11.8.0-cudnn8-ubuntu20.04.sh`