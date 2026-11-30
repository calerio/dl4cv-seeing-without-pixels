No pose, gaze or annotation data is stored in this repository, and our copies on the Bocconi cluster are not accessible from outside. To rerun
the code, download the data yourself from the sources below. The paths are the ones the job scripts expect, relative
to your home directory; change them in `scripts/slurm/` if yours differ.

## CamFormer release (public, from the authors' Google Drive)
Source: the Drive folder linked in the upstream `DATA.md`. Fetch with `gdown <folder url>`.

| What | Expected path | Size |
|---|---|---|
| Released checkpoints (4) | `~/dl4cv/seeing_without_pixels/checkpoints/` | 30 MB |
| Precomputed retrieval features | `~/dl4cv/seeing_without_pixels/retrieval_features/` | 145 MB |
| Pose trajectories: Ego-Exo4D, Ego-Exo4D Pi3, DynPose-100K, Nymeria | `~/dl4cv/data/camformer_data/` | about 18 GB |

Environment variables the upstream loaders expect:
```bash
export CAMFORMER_DATA=~/dl4cv/data/camformer_data
export EGOEXO4D_PRETRAIN_TRAJ_DIR="$CAMFORMER_DATA/data/egoexo4d_pretrain"
export DYNPOSE_DATA_DIR="$CAMFORMER_DATA"
export NYMERIA_DATA_DIR="$CAMFORMER_DATA"
export EGOEXO4D_PI3_TRAJ_DIR="$CAMFORMER_DATA/pi3_preds"   # only for --use_pi3_pose
```

## Ego-Exo4D (licensed)
Source: `egoexo -o ~/dl4cv/data/egoexo4d --parts metadata annotations take_eye_gaze --s3_profile egoexo4d -y` (from `pip install ego4d`). You need your own licence, requested from the Ego-Exo4D site; its download keys expire, so fetch everything you need in one go.

| What | Expected path | Size |
|---|---|---|
| Metadata (`takes.json`, `captures.json`, ...) | `~/dl4cv/data/egoexo4d/` | small |
| Annotations (keystep, proficiency, atomic descriptions, expert commentary, relations, ego pose, splits) | `~/dl4cv/data/egoexo4d/annotations/` | 11 GB |
| Eye gaze, 4,990 takes, 3D and 2D, general and personalized CSVs | `~/dl4cv/data/egoexo4d/takes/<take>/eye_gaze/` | 3.1 GB |

## Storage limits to know about
The cluster limits the number of files as well as the size: 1,000,000 per account (`beegfs quota list-usage`,
INODE column; `lquota` shows only gigabytes). The pose archives were made on a Mac, so every file has a `._name`
metadata twin that doubles the count. Unpack them with `tar -xf <archive> --exclude='._*'`.

## Environments
- `camformer`: Python 3.9 with the upstream `requirements.txt` (training and evaluation).
- `dl`: download tools only (`ego4d`, `gdown`, `awscli`).
