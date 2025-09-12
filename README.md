# dharmesh-repo

## Environment setup

<!-- FFCV no longer needed ... -->

The following is for my CUDA version of 12.6.
```
# 1) Create a new env (use conda-forge + strict priority for consistency)
conda create -n tda -y python=3.11
conda activate tda
conda config --env --add channels conda-forge
conda config --env --set channel_priority strict

# 2) Core scientific stack (BLAS pinned to OpenBLAS to avoid MKL/pip clashes)
conda install -y numpy=2.2.* scipy matplotlib jupyterlab jupyter_console scikit-learn numba \
  libblas=*=*openblas libcblas liblapack pkg-config libjpeg-turbo opencv

# 3) CUDA toolkit (optional but matches your original)
conda install -y -c nvidia cuda-toolkit=12.6

# 4) PyTorch w/ CUDA 12.6 wheels
python -m pip install -U pip setuptools wheel
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# 5) CuPy for CUDA 12.x
pip install -U cupy-cuda12x

# 6) FFCV — install without letting pip touch NumPy
pip install --no-deps --no-build-isolation ffcv

# Add ffcv’s runtime dependencies
pip install assertpy fastargs pytorch-pfn-extras terminaltables

# 7) TRAK/Traker (as in your original)
pip install "traker[fast]"
```
