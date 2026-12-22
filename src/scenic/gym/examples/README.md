# PCLA demo

`pcla_demo.py` runs `pcla_demo.scenic` as a gym environment (`ScenicGymEnv`) in CARLA, with three kinds of driver in one scene:

- the ego, driven by a pretrained [PCLA](https://github.com/MasoudJTehrani/PCLA) agent (`PCLABehavior`);
- an `RLCar`, driven by the actions passed to `env.step` (here a placeholder policy);
- a few cars driven by CARLA's autopilot (`AutopilotBehavior`).

Each episode ends when the ego reaches its destination, hits another car, or runs out of time (120 s).

## Prerequisites

- **A CARLA 0.9.15 server**, at `127.0.0.1:2000` (to use another address or port, set `param address` and `param port` in `pcla_demo.scenic`).
  - Start it without rendering, `CarlaUE4 -nullrhi` (on Linux, `CarlaUE4.sh -nullrhi`). The demo and its agent, CaRL, use no camera.
  - Without rendering, any camera sensor crashes the server.
  - A rendering server also works if it loads only this one map: CARLA 0.9.15 has been seen to crash on a second map load while rendering.
- **A Python 3.10 environment** with:
  - Scenic (`pip install -e .` in this repository);
  - PCLA's requirements (its `environment.yml`: PyTorch with CUDA and the agents' packages), with `carla==0.9.15` instead of its 0.9.16 and `shapely==2.0.7` instead of its 1.8.5.post1. Keep its `antlr4-python3-runtime==4.9.3` over Scenic's 4.11, which Scenic needs only for its Webots parser.
- **PCLA**, cloned with CaRL's weights and PCLA's assets (CaRL reads its per-town maps). In PCLA's folder:

  ```sh
  python pcla_functions/download_weights.py --agents carl
  python pcla_functions/download_assets.py
  ```

  Point the demo at that folder with the `PCLA_ROOT` environment variable (or `param pcla_root` in the scene).
- **An NVIDIA GPU.** CaRL needs well under 1 GB of GPU memory.

## Run

From this repository's root:

```sh
PCLA_ROOT=/path/to/PCLA python src/scenic/gym/examples/pcla_demo.py
```

The first episode takes a few seconds longer: it loads Town05 and the agent. Each episode prints its steps, how far the ego drove, why it ended, and how far each car is from its start.

## Other PCLA agents

Set `PCLA_AGENT` in `pcla_demo.scenic` to another name from PCLA's `agents.json`, in the form `<agent>_<variant>[_seed]`. Download that agent's weights first: `download_weights.py --list` shows the choices.

Most agents use cameras, so they need a rendering CARLA server, and they need more GPU memory: PlanT's weights are 1.5 GB, TransFuser v4's 4.6 GB. Only one PCLA-driven car per scene is supported.
