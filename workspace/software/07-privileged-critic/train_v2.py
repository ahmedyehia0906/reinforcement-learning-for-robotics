# SPDX-License-Identifier: Apache-2.0
# Builds on Shawn Hymel's reinforcement-learning-for-robotics.
"""
train.py with separate actor/critic gradient clipping and, for the privileged critic, zero-initialized
extra inputs. Curriculum, seeds, steps and export are train.py's own code. Same arguments:

    python train_v2.py --variant privileged --seed 42 --out runs/v2/privileged_v2_s42
"""
import train
from ppo_v2 import ZeroInitAgent, train_separate_clip

if __name__ == "__main__":
    # train.main() looks both names up in its module at call time.
    train.AsymmetricAgent = ZeroInitAgent
    train.train = train_separate_clip
    train.main()
