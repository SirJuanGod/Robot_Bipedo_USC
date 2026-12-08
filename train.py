import copy
import time
import torch
import argparse
from importlib import metadata

from environment import BipedGaitTrainingEnv
from ppo_cfg    import training_cfg   # ScaffoldRL: config de red y algoritmo
from run_logger import (               # ScaffoldRL: observabilidad del experimento
    setup_log_dir,
    save_cfg,
    print_run_summary,
)

try:
    try:
        if metadata.version("rsl-rl"):
            raise ImportError
    except metadata.PackageNotFoundError:
        if metadata.version("rsl-rl-lib").startswith("1."):
            raise ImportError
except (metadata.PackageNotFoundError, ImportError) as e:
    raise ImportError("Por favor instala 'rsl-rl-lib>=2.2.4'.") from e

from rsl_rl.runners import OnPolicyRunner

EXPERIMENT_NAME = "bipedo-usc-v1"

parser = argparse.ArgumentParser(add_help=True)
parser.add_argument("-n", "--num_envs",        type=int,   default=4096)
parser.add_argument("--max_iterations",        type=int,   default=2000)
parser.add_argument("-d", "--device",          type=str,   default="gpu")
parser.add_argument("-e", "--exp_name",        type=str,   default=EXPERIMENT_NAME)
parser.add_argument("--resume",                action="store_true")
parser.add_argument("--resume_path",           type=str,   default=None)
parser.add_argument("--record_interval",       type=int,   default=100)
parser.add_argument("--log_root",              type=str,   default="./logs",
                    help="Carpeta raíz de logs/checkpoints (p. ej. un Volume /Volumes/... en Databricks)")
parser.add_argument("--stage",                 type=int,   default=0,
                    help="Etapa inicial del currículo (0 stand, 1 walk, 2 run, 3 obstacles); útil al reanudar")
args = parser.parse_args()


def main():
    if args.device == "gpu" and not torch.cuda.is_available():
        print("⚠️  CUDA no disponible — forzando CPU (MuJoCo Warp en CPU es solo para pruebas).")
        args.device = "cpu"
    device = "cuda:0" if args.device == "gpu" else args.device
    if device == "cpu":
        torch.set_num_threads(min(6, torch.get_num_threads()))

    log_path = setup_log_dir(args.exp_name, resume=args.resume, base_dir=args.log_root)
    cfg = training_cfg(
        exp_name        = args.exp_name,
        max_iterations  = args.max_iterations,
        num_envs        = args.num_envs,
        record_interval = args.record_interval,
        resume          = args.resume,
        resume_path     = args.resume_path,
    )
    save_cfg(cfg, log_path)

    t0 = time.time()
    env = BipedGaitTrainingEnv(num_envs=args.num_envs, device=device, stage=args.stage)
    print(f"Entorno MuJoCo Warp listo en {time.time() - t0:.1f}s ({device})")

    print_run_summary(cfg, args.num_envs, args.max_iterations)
    runner = OnPolicyRunner(env, copy.deepcopy(cfg), log_path, device=device)
    if args.resume_path:
        runner.load(args.resume_path, map_location=str(device))
    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=False)
    env.close()


if __name__ == "__main__":
    main()
