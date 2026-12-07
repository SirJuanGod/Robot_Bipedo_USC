# Robot Bípedo USC — Entrenamiento RL con Sim2Real (MuJoCo Warp)

Proyecto de investigación de la Universidad Santiago de Cali para entrenar la locomoción de un robot bípedo
mediante **Aprendizaje por Refuerzo**. Se usa **PPO** de **rsl-rl-lib** con *critic* privilegiado y el simulador
**MuJoCo Warp** (MuJoCo en GPU; también corre en CPU para pruebas).

---

## Restricción Sim2Real: qué observa la política

La política (actor), que es lo único que se despliega en el robot real, **solo** observa:

| Entrada | Forma | Detalle |
|---------|-------|---------|
| IMU: giroscopio + acelerómetro | 6 × 5 frames | con ruido (`NOISE` en `environment.py`), acelerómetro en g |
| Última acción | 13 | la acción inmediatamente anterior |
| Cámara de profundidad frontal | 1 × 24 × 32 | normalizada a [0, 1] con alcance de 2 m; procesada por una CNN |

No hay comandos de velocidad ni reloj de marcha: el comportamiento lo define la etapa del currículo.
El *critic* (solo en entrenamiento) recibe además estado privilegiado: velocidades, articulaciones,
contactos, posición relativa de obstáculos y la etapa actual.

## Currículo

Una sola red pasa por las etapas en orden (`STAGES` en `environment.py`). Siempre hay empujones aleatorios.

| Etapa | Objetivo | Pasa a la siguiente cuando… |
|-------|----------|-----------------------------|
| 0 `stand` | quedarse quieto de pie; el empujón máximo sube de 0.05 a 0.40 m/s | ≥ 85 % de episodios llegan al timeout con el empujón máximo |
| 1 `walk` | avanzar a 0.3 m/s con marcha fluida (tiempo en el aire, alternancia de pies, suavidad de acciones) | supervivencia ≥ 85 % y seguimiento de velocidad ≥ 0.6 |
| 2 `run` | avanzar a 0.6 m/s con pasos más cortos y pies más altos | igual que arriba |
| 3 `obstacles` | caminar a 0.3 m/s entre 12 obstáculos colocados alrededor; chocar se penaliza | etapa final |

Cada etapa dura al menos `MIN_STEPS_PER_STAGE` pasos. El progreso se ve en TensorBoard (`Curriculum/*`).
La etapa no se guarda en el checkpoint: al reanudar usa `--stage`.

## Instalación

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # con GPU: instala antes el torch con CUDA que corresponda
python environment.py                    # autoverificación: robot de pie, cámara, currículo
```

## Uso

```bash
python train.py                          # GPU, 4096 entornos, 2000 iteraciones
python train.py -n 256 -d cpu --max_iterations 2   # prueba rápida en CPU
python train.py --resume_path logs/bipedo-usc-v1/model_1000.pt --stage 2   # reanudar en una etapa
python eval.py --stage 3                 # visor MuJoCo con el último checkpoint (requiere pantalla)
tensorboard --logdir=./logs
```

## Entrenar en GPU con Databricks (AI Runtime)

1. Instala la [Databricks CLI](https://docs.databricks.com/dev-tools/cli/install.html) ≥ 1.20 y autentícate:
   `databricks auth login --host https://<tu-workspace>.cloud.databricks.com --profile usc`
2. Crea (o elige) un Volume de Unity Catalog y pon su ruta en `LOG_ROOT` de `workload.yaml`.
3. Valida y lanza:
   ```bash
   databricks air run --file workload.yaml --dry-run -o json -p usc
   databricks air run --file workload.yaml --watch -p usc
   ```
4. Seguimiento: `databricks air list -p usc`, `databricks air logs <RUN_ID> -p usc`.
   Checkpoints y TensorBoard quedan en el Volume (`tensorboard --logdir <ruta descargada>`).

## Estructura

| Archivo | Contenido |
|---------|-----------|
| `environment.py` | entorno vectorizado MuJoCo Warp (`VecEnv` de rsl-rl): física, cámara, recompensas, currículo |
| `ppo_cfg.py` | PPO; actor `CNNModel` (IMU + acción + cámara), critic `MLPModel` |
| `train.py` / `eval.py` | entrenamiento y visualización |
| `workload.yaml` | job de Databricks AI Runtime (GPU) |
| `run_logger.py` | carpeta de logs y guardado de la configuración |
| `model/Bipedo.xml` | robot (Onshape → MJCF), incluye el sitio `imu` y la cámara `depth_cam` |
| `model/scene.xml` | suelo, obstáculos (cuerpos *mocap*) y sensores (contactos, IMU) |

> [!IMPORTANT]
> Se asume que el frente del robot es **+x** del cuerpo `cadera`. La posición del IMU y de la cámara en
> `model/Bipedo.xml` son aproximadas: ajústalas a dónde estén montados en el robot real.

## Detalles de simulación

- Paso físico 5 ms, control a 50 Hz (`DECIMATION = 4`). En GPU el paso físico + render se capturan en un CUDA graph.
- Actuadores de posición con kp/kv, amortiguamiento y fricción aleatorizados por entorno en cada reset;
  fuerza máxima por articulación (`MAX_FORCE`).
- Terminaciones: timeout (20 s), torso tocando el suelo, inclinación > 45°, estado no finito.
- La cámara no dibuja las mallas del propio robot (grupos de geoms 0 y 1 solamente).

## Rendimiento medido (CPU, 4 vCPU, sin GPU)

| Configuración | Pasos/s |
|---------------|---------|
| sin cámara, 1024 entornos | ~815 |
| con cámara + CNN, 256 entornos | ~541 |

Un entrenamiento completo (2000 iteraciones × 98 304 pasos ≈ 197 M pasos) tardaría ~100 h en CPU: usa GPU.

## Referencias

- **MuJoCo Warp**: https://github.com/google-deepmind/mujoco_warp
- **RSL-RL**: https://github.com/leggedrobotics/rsl_rl
- **PPO**: Schulman et al., 2017 — *Proximal Policy Optimization Algorithms*
- **Modelo CAD (Onshape)**: https://cad.onshape.com/documents/c4b361cf4ba327d1f57e882d/w/2ee79dd7520cc42214465bb5/e/7518343c4784b4c1e8e306be

## Historial de Versiones

| Versión | Cambios |
|---------|---------|
| v1.0 | Versión inicial del proyecto |
| v1.1 | Soporte para GPU |
| v1.2 | Implementación del currículo de aprendizaje |
| v2.0 | Sim2real con critic privilegiado, gait bípedo, domain randomization (Genesis) |
| v3.0 | Migración a MuJoCo Warp; currículo stand → walk → run → obstáculos; política solo con IMU + cámara + última acción |

**Proyecto**: Robot Bípedo USC — Universidad Santiago de Cali, 2024–2026
