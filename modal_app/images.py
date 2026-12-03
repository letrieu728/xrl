"""Modal container images, shared volume, and secret definitions.

Two separate images keep responsibilities isolated:
- ``rl_image``: CPU-only PyTorch + Gymnasium Box2D + PPO/surrogate/rliable/wandb stack.
- ``r_image``: Linux R + dbarts + rpy2 stack for causal effect estimation and S3 bridge diagnostics.
"""

from pathlib import Path

import modal

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REMOTE_PROJECT_DIR = "/root/xrl"
VOLUME_NAME = "causalxrl-adapt-vol"
VOLUME_MOUNT_PATH = "/vol"
WANDB_SECRET_NAME = "wandb-secret"

COMMON_IGNORE = [
    ".venv/**",
    ".venv",
    "venv/**",
    "__pycache__/**",
    "**/__pycache__/**",
    ".pytest_cache/**",
    ".git/**",
    "wandb/**",
    "runs/**",
    "checkpoints/**",
    "muc3/results/**",
    "*.pt",
    "*.pth",
    "*.rds",
]

rl_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("swig", "build-essential", "git")
    .pip_install(
        "torch==2.5.1+cpu",
        extra_index_url="https://download.pytorch.org/whl/cpu",
    )
    .pip_install(
        "gymnasium[box2d]==1.4.0",
        "box2d==2.3.10",
        "numpy==2.4.6",
        "scipy==1.17.1",
        "pandas==3.1.2",
        "scikit-learn==1.9.1",
        "pyyaml==6.0.4",
        "networkx==3.6.1",
        "rliable==1.2.0",
        "wandb==0.31.2",
        "matplotlib==3.11.2",
        "seaborn==0.13.2",
        "pytest==9.2.0",
    )
    .env({"PYTHONPATH": REMOTE_PROJECT_DIR, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    .add_local_dir(
        str(PROJECT_ROOT),
        remote_path=REMOTE_PROJECT_DIR,
        ignore=COMMON_IGNORE,
    )
)

r_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(
        "r-base",
        "r-base-dev",
        "libpcre2-dev",
        "liblzma-dev",
        "libbz2-dev",
        "zlib1g-dev",
        "libicu-dev",
        "pkg-config",
        "build-essential",
        "git",
    )
    .run_commands(
        "Rscript -e \"install.packages('dbarts', repos='https://cloud.r-project.org', Ncpus=4); stopifnot(requireNamespace('dbarts', quietly=TRUE))\"",
    )
    .pip_install(
        "rpy2==3.5.17",
        "numpy==2.4.6",
        "scipy==1.17.1",
        "pandas==3.1.2",
        "scikit-learn==1.9.1",
        "pyyaml==6.0.4",
        "networkx==3.6.1",
        "wandb==0.31.2",
        "pytest==9.2.0",
    )
    .env({"PYTHONPATH": REMOTE_PROJECT_DIR})
    .add_local_dir(
        str(PROJECT_ROOT),
        remote_path=REMOTE_PROJECT_DIR,
        ignore=COMMON_IGNORE,
    )
)


def get_volume() -> modal.Volume:
    """Return the shared persistent Modal volume (creating it if needed)."""
    return modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def get_wandb_secret() -> modal.Secret:
    """Return the user's preconfigured W&B secret."""
    return modal.Secret.from_name(WANDB_SECRET_NAME)
