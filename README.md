<div align="center">

# Bring My Cup! ☕<br>Personalizing Vision-Language-Action Models with Visual Attentive Prompting

[![arXiv](https://img.shields.io/badge/arXiv-2512.20014-b31b1b.svg)](https://arxiv.org/abs/2512.20014)
[![PDF](https://img.shields.io/badge/PDF-Download-red.svg)](https://arxiv.org/pdf/2512.20014)
[![Project Page](https://img.shields.io/badge/Project-Website-blue)](https://vap-project.github.io)
[![HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-yellow)](https://huggingface.co/leesangoh)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

<br>

<img src="./static/images/banner.png" width="100%" alt="VAP Banner">

<p align="center" style="font-size: 1.1rem; margin-top: 20px;">
  <i>"To be truly useful in daily life, robots must discern the subtle details that distinguish <strong>'a cup'</strong> from <strong>'my cup.'</strong>"</i>
</p>

<table align="center" style="border-collapse: collapse; border: none;">
  <tr>
    <td align="center" width="25%" style="border: none; padding: 5px;">
      <img src="./static/videos/simpler_bridge_camera.gif" width="100%" style="border-radius: 10px;" alt="Put my camera on towel">
      <br><b>"Put my camera on towel"</b>
    </td>
    <td align="center" width="25%" style="border: none; padding: 5px;">
      <img src="./static/videos/simpler_fractal_pen_holder_matching.gif" width="100%" style="border-radius: 10px;" alt="Pick my pen holder">
      <br><b>"Pick my pen holder"</b>
    </td>
    <td align="center" width="25%" style="border: none; padding: 5px;">
      <img src="./static/videos/vlabench_leather_bag.gif" width="100%" style="border-radius: 10px;" alt="Select my leather bag">
      <br><b>"Select my leather bag"</b>
    </td>
    <td align="center" width="25%" style="border: none; padding: 5px;">
      <img src="./static/videos/simpler_bridge_straw_cup.gif" width="100%" style="border-radius: 10px;" alt="Put my straw cup into the basket">
      <br><b>"Put my straw cup into the basket"</b>
    </td>
  </tr>
</table>

<h3><span style="font-weight:700;">VAP</span> enables frozen VLA models to manipulate user-specific objects among visually similar distractors.</h3>

</div>

---

## 📖 Abstract

While Vision-Language-Action (VLA) models generalize well to generic instructions, they struggle with personalized commands such as "bring my cup," where the robot must act on one specific instance among visually similar objects. We study this setting of manipulating personal objects, in which a VLA must identify and control a user-specific object unseen during training using only a few reference images.

To address this challenge, we propose **Visual Attentive Prompting (VAP)**, a simple-yet-effective training-free perceptual adapter that equips frozen VLAs with top-down selective attention. VAP treats the reference images as a non-parametric visual memory, grounds the personal object in the scene through open-vocabulary detection and embedding-based matching, and then injects this grounding as a visual prompt by highlighting the object and rewriting the instruction.

We construct two simulation benchmarks, Personalized-SIMPLER and Personalized-VLABench, and a real-world tabletop benchmark to evaluate personalized manipulation across multiple robots and tasks. Experiments show that VAP consistently outperforms generic policies and token-learning baselines in both success rate and correct-object manipulation, helping to bridge the gap between semantic understanding and instance-level control.

<div align="center">
  <img src="./static/images/pipeline.png" alt="VAP Pipeline" width="100%"/>
  <p><i>Overview of Visual Attentive Prompting (VAP)</i></p>
</div>

---

## 🛠️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/Leesangoh/VAP.git
cd VAP
```

### 2. Download Submodules & Assets

**Step A: Download Maniskill2 Submodule**
(Code and assets are adapted to Personalized-SIMPLER)
```bash
git submodule update --init --recursive
```

**Step B: Download Personalized-VLABench Assets**
Please download the following assets and place them in the specified directories.

1.  **User-provided Object Photos**: [Download Link](https://drive.google.com/file/d/12bAKnmlTmVXuT0SEmDUhgLkMJVmu7Tjb/view?usp=drive_link)
    * Unzip into `${VAP_HOME}/datasets`
2.  **Personalized-VLABench Assets**: [Download Link](https://drive.google.com/file/d/1JLoNanInxlTHmc-blqV4imTBBbylyJeV/view?usp=drive_link)
    * Unzip into `${VAP_HOME}/src/simulation/VLABench/VLABench/assets` (Overwrite existing files)

> *Note: You may use `gdown` or manually download/unzip them.*

### 3. Environment Setup

To conduct training and experiments, **4 environments** are needed in total.

First, set your environment variables:
```bash
export VAP_HOME=path_to_VAP_directory        # e.g., /home/user/VAP
export HF_HOME=path_to_huggingface_home      # e.g., /home/user/.cache/huggingface
```

Create the conda environments:
```bash
conda create -n openpi_torch python=3.11 -y
conda create -n simpler python=3.10 -y
conda create -n vlabench python=3.10 -y
conda create -n vap_server python=3.10 -y
```

#### 🐍 A. Setting `openpi_torch` Environment
*Used for running pi0 server (including real-world vap server)*

```bash
conda activate openpi_torch
cd $VAP_HOME
cd src/simulation/models/openpi_torch
pip install -r requirements.txt
cd packages/openpi-client
pip install -e .
cd ../../
pip install -e .

# Replace transformers modules
cd $VAP_HOME/src/simulation/models/openpi_torch
cp -r ./src/openpi/models_pytorch/transformers_replace/* $(python -c "import transformers; print(transformers.__path__[0])")
conda deactivate
```

#### 🤖 B. Setting `simpler` Environment
*Used for performing Personalized-SIMPLER simulation*

```bash
conda activate simpler
cd $VAP_HOME
cd src/simulation/SIMPLER/ManiSkill2_real2sim
pip install -e .
cd ../
pip install -e .

# Core dependencies
pip install torch
pip install tensorflow==2.15.0
pip install pandas
pip install matplotlib
pip install omegaconf
pip install mediapy
pip install websockets
pip install flax==0.5
pip install jax==0.4.1
pip uninstall jaxlib # Remove to avoid version conflict with Octo
pip install msgpack
pip install hydra-core
pip install einops
pip install transformers==4.56.0
pip install torchvision
pip install bitsandbytes

# Install lerobot, specific transformers versions if needed
# install transformers==4.52.0 for compatibility of HaomingSong's gemma configuration
# install transformers==4.53.2 for using paligemma

pip install "jaxlib==0.4.1" -i https://us-python.pkg.dev/ml-oss-artifacts-published/jax/simple/
pip install numpy==1.24.4 # for version control

# Note: You can ignore pip dependency errors
conda deactivate
```
*For vulkan error shooting, refer to: [ManiSkill2 Installation Guide](https://maniskill.readthedocs.io/en/latest/user_guide/getting_started/installation.html)*

#### 🧪 C. Setting `vlabench` Environment
*Used for performing Personalized-VLABench simulation*

```bash
conda activate vlabench
cd $VAP_HOME
cd src/simulation/VLABench
pip install -r requirements.txt
pip install -e .
pip install websockets
pip install msgpack
pip install torchvision
conda deactivate
```

#### 🖥️ D. Setting `vap_server` Environment
*Used for running VAP server for real-world experiments*

```bash
conda activate vap_server
cd $VAP_HOME
pip install torch torchvision
pip install numpy msgpack websockets pillow requests
pip install --upgrade transformers accelerate
pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.2/flash_attn-2.8.2+cu12torch2.7cxx11abiTRUE-cp310-cp310-
linux_x86_64.whl
conda deactivate
```

### 4. Download Checkpoints

Download pi checkpoints for simulations.

**A. Paligemma Checkpoint**
```bash
cd $HF_HOME
git clone https://huggingface.co/google/paligemma-3b-pt-224
```

**B. Bridge/Fractal Checkpoints (for Personalized-SIMPLER)**
```bash
cd $HF_HOME
mkdir open-pi-zero
cd open-pi-zero

# Bridge Checkpoint
wget -c -O bridge_beta_step19296_2024-12-26_22-30_42.pt \
"https://huggingface.co/allenzren/open-pi-zero/resolve/main/bridge_beta_step19296_2024-12-26_22-30_42.pt?download=true"

# Fractal Checkpoint
wget -c -O fractal_beta_step29576_2024-12-29_13-10_42.pt \
"https://huggingface.co/allenzren/open-pi-zero/resolve/main/fractal_beta_step29576_2024-12-29_13-10_42.pt?download=true"
```

**C. VLABench Checkpoints (for Personalized-VLABench)**
Download `model.safetensors` and place it in `$HF_HOME/pi05-vlabench`.

* **Option 1:** [Google Drive Download](https://drive.google.com/file/d/1YsbdcRRrITMBUTAWjLYKyiTFZ4QfL754/view?usp=drive_link)
* **Option 2:** [HuggingFace Repo](https://huggingface.co/leesangoh/pi05-vlabench)

```bash
cd $HF_HOME
mkdir pi05-vlabench
# Place the downloaded model.safetensors here
```

---

## 🚀 Run

### 1. Personalized-SIMPLER
```bash
cd $VAP_HOME
conda activate simpler
bash ./scripts/run_personalized_simpler_vap.sh
```

### 2. Personalized-VLABench
```bash
cd $VAP_HOME
bash ./scripts/run_personalized_vlabench_vap.sh
```

### 3. Real-world Scenarios
```bash
cd $VAP_HOME
# Update datasets/train/real/personal_object_registration.json by replacing ${VAP_HOME} with your actual absolute path. 
# Furthermore, you can configure this file and directory with your own custom object images.
bash ./scripts/run_realworld_vap_server.sh
```
> **Note:** You can use `vap_server`'s API to adapt VAP to your own real-world models. In our experiment, we used [HuggingFace LeRobot](https://github.com/huggingface/lerobot).

---

## 📝 Citation

If you find this work useful in your research, please cite:

```bibtex
@article{lee2025bring,
  title={Bring My Cup! Personalizing Vision-Language-Action Models with Visual Attentive Prompting},
  author={Lee, Sangoh and Mo, Sangwoo and Han, Wook-Shin},
  journal={arXiv preprint arXiv:2512.20014},
  year={2025}
}
```