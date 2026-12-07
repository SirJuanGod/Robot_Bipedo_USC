import os
import glob
import time
import torch
import pickle
import argparse
import mujoco
import mujoco.viewer

from environment import BipedGaitTrainingEnv
from rsl_rl.runners import OnPolicyRunner

EXPERIMENT_NAME = "bipedo-usc-v1"

parser = argparse.ArgumentParser(add_help=True)
parser.add_argument("-d", "--device", type=str, default="cpu")
parser.add_argument("-e", "--exp_name", type=str, default=EXPERIMENT_NAME)
parser.add_argument("--stage", type=int, default=3, help="Etapa del currículo a visualizar")
args = parser.parse_args()


def get_latest_model(log_dir: str) -> str:
    """Último checkpoint model_<n>.pt del directorio de logs."""
    model_checkpoints = glob.glob(os.path.join(log_dir, "model_*.pt"))
    if len(model_checkpoints) == 0:
        print(f"Warning: No model files found at '{log_dir}' (you might need to train more).")
        exit(1)
    return max(model_checkpoints, key=lambda x: int(os.path.basename(x).split("_")[1].split(".")[0]))


def main():
    device = "cuda:0" if args.device == "gpu" else args.device
    log_path = f"./logs/{args.exp_name}"
    cfgs = pickle.load(open(f"{log_path}/cfgs.pkl", "rb"))
    if isinstance(cfgs, list):
        if len(cfgs) == 0:
            raise RuntimeError(f"Loaded cfgs.pkl from '{log_path}' but it contains no configurations.")
        cfg = cfgs[0]
    else:
        cfg = cfgs
    model = get_latest_model(log_path)

    env = BipedGaitTrainingEnv(num_envs=1, device=device, stage=args.stage)
    print(f"🎬 Cargando {model} ...")
    runner = OnPolicyRunner(env, cfg, log_path, device=device)
    runner.load(model)
    policy = runner.get_inference_policy(device=device)

    # Visor MuJoCo: copia el estado del mundo 0 de MuJoCo Warp a un MjData para dibujarlo
    mjd = mujoco.MjData(env.mjm)
    obs = env.get_observations()
    with mujoco.viewer.launch_passive(env.mjm, mjd) as viewer, torch.no_grad():
        while viewer.is_running():
            t = time.time()
            obs, _, _, _ = env.step(policy(obs))
            mjd.qpos[:] = env._qpos[0].cpu().numpy()
            mjd.mocap_pos[:] = env._mocap_pos[0].cpu().numpy()
            mujoco.mj_forward(env.mjm, mjd)
            viewer.sync()
            time.sleep(max(0.0, env.dt - (time.time() - t)))


if __name__ == "__main__":
    main()
