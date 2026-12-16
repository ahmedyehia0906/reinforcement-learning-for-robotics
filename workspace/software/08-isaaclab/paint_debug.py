# SPDX-License-Identifier: Apache-2.0
import argparse
from isaaclab.app import AppLauncher
parser = argparse.ArgumentParser(); AppLauncher.add_app_launcher_args(parser); args = parser.parse_args(); args.headless = True
app = AppLauncher(args).app
import omni.usd
from bala2_env import Bala2Env, Bala2EnvCfg
cfg = Bala2EnvCfg(); cfg.scene.num_envs = 2
env = Bala2Env(cfg)
stage = omni.usd.get_context().get_stage()
for prim in stage.Traverse():
    p = str(prim.GetPath())
    if p.startswith("/World/envs/env_0/Robot") or p.startswith("/World/envs/env_1/Robot/chassis") or "Looks" in p:
        from pxr import UsdShade
        b = UsdShade.MaterialBindingAPI(prim).GetDirectBinding().GetMaterialPath()
        print("PRIM", p, prim.GetTypeName(), "bound:", b, "instanceable", prim.IsInstanceable(), flush=True)
import os, sys
sys.stdout.flush(); os._exit(0)
