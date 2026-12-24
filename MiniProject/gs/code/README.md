uv venv --python 3.12
source .venv/bin/activate
uv pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install -r requirements.txt
python check_setup.py

python -c "import torch; print(torch.version.cuda)" 
12.8

nvcc --version
SETUP NVCC outside the UV environment on a linux WSL2 machine
wget https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt update
sudo apt install cuda-toolkit-12-8 build-essential
echo 'export CUDA_HOME=/usr/local/cuda-12.8' >> ~/.bashrc
In new terminal:
 source ~/.bashrc
 echo $CUDA_HOME
 nvcc --version
nvcc: NVIDIA (R) Cuda compiler driver
Copyright (c) 2005-2025 NVIDIA Corporation
Built on Fri_Feb_21_20:23:50_PST_2025
Cuda compilation tools, release 12.8, V12.8.93
Build cuda_12.8.r12.8/compiler.35583870_0

g++ version
g++ (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0
Copyright (C) 2023 Free Software Foundation, Inc.
This is free software; see the source for copying conditions.  There is NO
warranty; not even for MERCHANTABILITY or FITNESS FOR A PARTICULARPURPOSE.

Apparently, I built uv .venv with the locally installed python 3.12 which doesn't include the dev headers. I simply upgraded the local 3.12, but next time should use self-contained python in uv.
sudo apt install python3.12-dev