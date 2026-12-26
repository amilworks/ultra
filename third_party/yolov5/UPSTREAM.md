# Where this folder comes from

A modified copy of [YOLOv5](https://github.com/ultralytics/yolov5) by Ultralytics, tag `v7.0`, commit `915bbf294bb74c859f0b41f1c23bc395014ea679`.

License: GNU General Public License v3.0, see [LICENSE](LICENSE). The rest of this repository is under the MIT License.

RareSpot starts `detect.py`, `val.py` and `train.py` as programs of their own. `ultra_deepagents/rarespot/spectral.py` and `ultra_deepagents/training/checkpoint_opt.py` import `models` and `utils`. The sandbox image and the compute image copy this folder, and the training worker mounts it.

## Changed files

Undoing these changes gives the files of `v7.0` byte for byte.

| File | Change | Since |
| --- | --- | --- |
| `utils/pkg_compat.py` | New. `pkg_resources`, or a stand-in for the part of it that YOLOv5 calls where setuptools doesn't bring it. | 2026-04-08 |
| `utils/general.py` | Takes `pkg` from `utils/pkg_compat.py`. | 2026-04-08 |
| | IPython is optional. Without it `is_notebook()` is false. | 2026-06-19 |
| `utils/loggers/__init__.py` | Takes `pkg` from `utils/pkg_compat.py`. | 2026-04-08 |
| `utils/plots.py` | seaborn is optional. Without it `plot_labels` leaves out the correlogram and two histograms. | 2026-04-08 |
| `models/common.py` | Added layers: `C3TRMHC`, `C3MoE`, `CoordAtt`, `WeightedConcat` and what they are built from (`HyperTransformerBlock`, `MHCTransformerLayer`, `MHCSequenceConnection`, `TopKMoEBottleneck` and three functions). `RareSpotWeights.pt` uses none of them. | 2026-04-08 |
| | IPython is optional. | 2026-06-19 |
| `models/yolo.py` | `parse_model` knows the four added layers. | 2026-04-08 |
| `train.py` | `torch.amp` instead of `torch.cuda.amp`. Without a CUDA device there is no autocast. | 2026-04-08 |
| | Option `--skip-final-val`. RareSpot doesn't use it. | 2026-04-08 |
| | BatchNorm layers in frozen layers stay in evaluation mode in every epoch. | 2026-12-26 |

To see them, compare with a clone of the tag:

```bash
git clone --depth 1 --branch v7.0 https://github.com/ultralytics/yolov5 /tmp/yolov5
git diff --no-index --diff-filter=AM /tmp/yolov5 third_party/yolov5
```

## Missing files

`data/` (example datasets, hyperparameters and pictures) and `utils/loggers/comet/optimizer_config.json` were never here. The defaults of `--source`, `--data` and `--hyp` name files in `data/`, so always pass these options.

Removed on 2026-12-26, because detection, validation and training load none of it:

- classification and segmentation: `classify/`, `segment/`, `models/segment/` and `utils/segment/` except for `general.py`, which `utils/plots.py` imports
- `benchmarks.py` and `hubconf.py`
- `utils/aws/`, `utils/docker/`, `utils/flask_rest_api/` and `utils/google_app_engine/`
- the parameter searches in `utils/loggers/` (`hpo.py`, `sweep.py`, `sweep.yaml`) and `log_dataset.py`
- the notebooks, `CONTRIBUTING.md`, `setup.cfg` and the settings for Git, GitHub, Docker and pre-commit, except for `.gitignore`

## The number in an evaluation

Each evaluation records the code it ran as `runtime.yolov5`. For this folder:

```bash
cd third_party/yolov5
find . -name '*.py' | sed 's|^\./||' | LC_ALL=C sort | xargs shasum -a 256 | shasum -a 256 | cut -c1-12
```
