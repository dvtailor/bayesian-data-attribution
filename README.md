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
```