"""Single place where every filesystem path lives.

Override any of these without editing code by exporting the matching
environment variable, e.g.

    export TVSD_DIR=/scratch/tvsd
    export THINGS_DIR=/scratch/things_images/object_images
    export ENCODING_OUTPUT_DIR=$PWD/runs

Defaults assume the layout

    <repo>/pretrained_readout/data/tvsd/           *.mat  (see README)
    <repo>/pretrained_readout/data/things_images/object_images/   *.jpg
    <repo>/pretrained_readout/runs/                (created on first train)
"""
import os

_HERE = os.path.dirname(os.path.abspath(__file__))

# Root of the local data tree; only used to build the defaults below.
DATA_DIR = os.environ.get("ENCODING_DATA_DIR", os.path.join(_HERE, "data"))

# TVSD .mat files: monkeyN_THINGS_normMUA.mat, monkeyF_THINGS_normMUA.mat,
# things_imgs.mat, and (only for the noise ceiling) THINGS_MUA_trials_*.mat
TVSD_DIR = os.environ.get("TVSD_DIR", os.path.join(DATA_DIR, "tvsd"))

# THINGS stimulus images, as referenced by things_imgs.mat
THINGS_DIR = os.environ.get(
    "THINGS_DIR", os.path.join(DATA_DIR, "things_images", "object_images")
)

# Where trained models / figures / summaries are written.
OUTPUT_DIR = os.environ.get("ENCODING_OUTPUT_DIR", os.path.join(_HERE, "runs"))


def require(path, what):
    """Fail early with an actionable message instead of a deep h5py traceback."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{what} not found at:\n    {path}\n"
            f"Set the corresponding environment variable (see pretrained_readout/paths.py) "
            f"or place the data there. See pretrained_readout/README.md section 'Data you need'."
        )
    return path
