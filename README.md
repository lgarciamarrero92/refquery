# RefQuery

This repository implements the RefQuery method described in [*Lightweight and Scalable Transfer Learning Framework for Load Disaggregation*](https://ieeexplore.ieee.org/document/11851609) and provides runnable examples for NILMTK.

![The three stages of RefQuery: source-domain training, target-domain adaptation, and load disaggregation](docs/images/refquery-framework.png)

*Figure 1 from the [RefQuery paper](https://ieeexplore.ieee.org/document/11851609).*

The repository is organized into three main components.

- `refquery_stage_i.py` contains Stage I source-domain training.
- `refquery_stage_ii_iii.py` contains the NILMTK `Disaggregator`: the training period performs Stage-II adaptation and the test period performs Stage-III disaggregation.
- `pretrained/` contains the Stage-I encoder, head, and normalization artefacts used by the included Stage II/III examples.

The supplied models allow a user to reproduce Stage II/III without retraining Stage I.

## RefQuery in Practice

Want to see RefQuery in action? Check out [NILM for Home Assistant](https://github.com/lgarciamarrero92/ha-nilm), where RefQuery turns whole-home electricity readings into appliance-level estimates in real homes.

## Requirements

Use Python 3.11. This matches the current NILMTK-Contrib installation guidance and the environment in which this package was verified. You need Git, `uv`, and a locally available NILMTK HDF5 dataset. Dataset files are not redistributed by this repository.

The examples below use `uv`, as in the NILMTK-Contrib installation documentation.

## Fresh installation

Run the following steps in order.

1. Download the repository and enter its directory.

```powershell
git clone https://github.com/lgarciamarrero92/refquery.git
cd refquery
```

2. Install `uv`, used to create and manage the local environment.

```powershell
python -m pip install --upgrade uv
```

3. Create a Python 3.11 environment inside this repository.

```powershell
uv venv --python 3.11 .env
```

4. Activate the environment.

   Windows PowerShell:

   ```powershell
   .\.env\Scripts\Activate.ps1
   ```

   Linux or macOS:

   ```bash
   source .env/bin/activate
   ```

5. Install NILMTK and NILMTK-Contrib.

```powershell
uv pip install "nilmtk-contrib[nilm] @ git+https://github.com/nilmtk/nilmtk-contrib.git"
```

6. Install TensorFlow for RefQuery models and Jupyter for the example notebook.

```powershell
uv pip install tensorflow==2.15.1 notebook
```

7. Install the RefQuery modules from this cloned repository.

```powershell
uv pip install -e .
```

This creates an isolated `.env` environment inside the project. Keeping the checkout as the working directory also makes the included `pretrained/` artefacts available to the examples.

Verify the installation before using a dataset:

```powershell
python -c "from nilmtk.api import API; from refquery_stage_ii_iii import RefQuery; print('RefQuery and NILMTK are ready')"
```

## Run the Stage-II/III examples

1. Obtain REDD and UK-DALE and convert/download them as NILMTK HDF5 files named `redd.h5` and `ukdale.h5`. Put both files in a directory of your choice, for example `D:\NILM-data`.
2. From the repository root, start Jupyter:

   ```powershell
   python -m notebook example_stage_ii_iii.ipynb
   ```

3. In the first notebook cell, set `DATA_DIR` to the directory containing both dataset files, for example:

   ```python
   DATA_DIR = Path(r"D:\NILM-data")
   ```

4. Run every cell in order.

The notebook uses NILMTK's standard experiment interface:

```python
from nilmtk.api import API
from refquery_stage_ii_iii import RefQuery
```

It uses the exact Stage-I artefacts in `pretrained/`, the experimental sampling rate (8 seconds), sequence length (599), embedding size (128), head size (128), batch size (1024), and 1000-epoch maximum adaptation schedule. The latter is a maximum: the original early-stopping callback can finish earlier.

The examples use a fixed ON/OFF threshold of 0.5 by default. To estimate a threshold for each appliance, set `ESTIMATE_ONOFF_THRESHOLD = True` in the setup cell. RefQuery selects the threshold that maximizes F1 on the adaptation data and applies it to the test period.

## How RefQuery Training and Testing Work

NILMTK calls `partial_fit(train_mains, train_appliances)` for the training period. In this implementation, `partial_fit` performs RefQuery adaptation:

1. The packaged Stage-I encoder and prediction head are loaded from `pretrained/` and kept fixed.
2. The reference embedding for each appliance is adapted using only the API training period (Stage II).
3. `disaggregate_chunk` uses the adapted embedding and fixed Stage-I models on each API test chunk (Stage III).

## Stage I

Stage I is provided separately in `refquery_stage_i.py` so that source-domain training is independent from the NILMTK disaggregator. It produces an encoder, a head model, and a matching normalization file. Stage II/III artefacts must always be used as a matching set: do not combine models from one Stage-I run with the normalization file from another.

Use the three files already under `pretrained/` to run the included Stage II/III examples. Retrain Stage I only when creating a new pretrained model set.

To run Stage-I training with the included configuration, obtain `refit.h5`, then run:

```powershell
python -m notebook example_stage_i_training.ipynb
```

Set `DATA_DIR` in the first cell to the directory containing `refit.h5`, then run the notebook in order. It trains on REFIT houses 1-20 from 2014-06-01 to 2014-07-01 and writes the trained models and `normalization.json` to the current directory.

## Included artefacts

`pretrained/` is intentionally versioned with this repository and contains:

```text
best_embedding_model_E128_H128.h5
best_head_model_E128_H128.h5
norm.json
```

These are the pretrained files loaded by the Stage II/III implementation. Keep them beside the code when cloning, copying, or packaging the repository.

Git ignores the model and normalization files generated in the repository root, the reference embeddings saved during adaptation, and Jupyter checkpoints.

## Citation

If you use RefQuery in your research, please cite the [paper](https://ieeexplore.ieee.org/document/11851609).

```bibtex
@article{garcia_marrero2026refquery,
  author  = {Garcia-Marrero, Luis E. and Petrone, Giovanni and Monmasson, Eric},
  title   = {Lightweight and Scalable Transfer Learning Framework for Load Disaggregation},
  journal = {IEEE Transactions on Industrial Informatics},
  year    = {2026},
  pages   = {1--12},
  doi     = {10.1109/TII.2026.3762311}
}
```
