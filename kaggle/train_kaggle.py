"""Kernel de Kaggle (GPU T4 gratis): clona la rama, instala dependencias y entrena.

Lanzar desde el repo:  kaggle kernels push -p kaggle
Resultados (checkpoints + TensorBoard) en la pestaña Output del kernel: /kaggle/working/logs
"""
import subprocess

REPO = "https://github.com/SirJuanGod/Robot_Bipedo_USC.git"
BRANCH = "bicoding/focused-ride-8uyg6h"


def sh(cmd: str, check: bool = True):
    print("+", cmd, flush=True)
    return subprocess.run(cmd, shell=True, check=check)


sh(f"git clone -q --depth 1 -b {BRANCH} {REPO} /tmp/repo")
# Se conserva el torch con CUDA que trae Kaggle
sh("cd /tmp/repo && grep -v '^torch==' requirements.txt > /tmp/reqs.txt && pip install -q -r /tmp/reqs.txt")
sh("nvidia-smi && python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'")
sh("cd /tmp/repo && python environment.py")
# Kaggle corta las sesiones GPU a las 12 h y entonces no guarda la salida: paramos antes para conservar checkpoints.
sh("cd /tmp/repo && timeout 11h python train.py -n 4096 --max_iterations 3000 -e bipedo-usc-v2 --stage 1 --resume_path logs/bipedo-usc-v1/model_1700.pt --log_root /kaggle/working/logs", check=False)
