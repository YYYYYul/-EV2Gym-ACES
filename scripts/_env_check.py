import sys
import os
# Add project root to sys.path so agent/ module can be found
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
print("Python:", sys.executable, sys.version)
print("Project root:", PROJECT_ROOT)
print()

try:
    import torch
    print("torch:", torch.__version__, "cuda:", torch.cuda.is_available())
except ImportError as e:
    print("torch: FAIL", e)

try:
    import gymnasium
    print("gymnasium:", gymnasium.__version__)
except ImportError as e:
    print("gymnasium: FAIL", e)

try:
    import numpy
    print("numpy:", numpy.__version__)
except ImportError as e:
    print("numpy: FAIL", e)

try:
    import yaml
    print("pyyaml: OK")
except ImportError as e:
    print("pyyaml: FAIL", e)

try:
    import wandb
    print("wandb:", wandb.__version__)
except ImportError as e:
    print("wandb: FAIL", e)

print()
print("--- agent module check ---")
try:
    from agent.reward import Grid_V2G_profitmaxV2
    print("agent.reward.Grid_V2G_profitmaxV2: OK")
except ImportError as e:
    print("agent.reward.Grid_V2G_profitmaxV2: FAIL", e)
except ModuleNotFoundError as e:
    print("agent module: MISSING", e)

try:
    from agent.state import V2G_grid_state_ModelBasedRL
    print("agent.state: OK")
except ImportError as e:
    print("agent.state: FAIL", e)
except ModuleNotFoundError as e:
    print("agent module: MISSING", e)

try:
    from agent.utils import ReplayBuffer
    print("agent.utils.ReplayBuffer: OK")
except ImportError as e:
    print("agent.utils.ReplayBuffer: FAIL", e)
except ModuleNotFoundError as e:
    print("agent module: MISSING", e)

try:
    from agent.transition_fn import V2G_Grid_StateTransition
    print("agent.transition_fn: OK")
except ImportError as e:
    print("agent.transition_fn: FAIL", e)
except ModuleNotFoundError as e:
    print("agent module: MISSING", e)

try:
    from agent.loss_fn import V2GridLoss
    print("agent.loss_fn: OK")
except ImportError as e:
    print("agent.loss_fn: FAIL", e)
except ModuleNotFoundError as e:
    print("agent module: MISSING", e)
