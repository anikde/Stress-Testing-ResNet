## Create environment

First stop is to have conda setup in your system if you dont have.
### check
```
conda --version
```
If Conda is installed and configured correctly, this command will return the installed version number (e.g., conda 24.5.0).

and if Conda is not available please follow the instructions [here](https://www.anaconda.com/docs/getting-started/miniconda/install#linux-terminal-installer)

```
conda create -n cifar python=3.9
conda activate cifar
pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cu118


```