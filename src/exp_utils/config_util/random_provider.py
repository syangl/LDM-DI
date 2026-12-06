import random
from pathlib import Path

import numpy as np
import torch

from exp_utils.config_util.attack_config import attack_args

# create global random
global_random = random.Random()
# set seed
global_random.seed(attack_args.global_seed)


def save_random_state(path):
    state = np.random.get_state()
    pending = Path(path).with_suffix('.partial.pt')
    torch.save({'torch': torch.get_rng_state(), 
                'cuda': torch.cuda.get_rng_state_all(),
                'numpy': (state[0], state[1].tolist(), *state[2:]),
                'python': random.getstate(), 
                'provider': global_random.getstate()}, pending)
    pending.replace(path)


def load_random_state(path):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    torch.set_rng_state(saved['torch'])
    torch.cuda.set_rng_state_all(saved['cuda'])
    state = saved['numpy']
    np.random.set_state((state[0], np.asarray(state[1], dtype=np.uint32), *state[2:]))
    random.setstate(saved['python'])
    global_random.setstate(saved['provider'])
