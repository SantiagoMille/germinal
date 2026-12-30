# Installation Instructions

This guide walks you through setting up the **Germinal** environment and installing all necessary dependencies.

---

## 1. Create and Activate Conda Environment

```bash
conda create --name germinal python=3.10
conda activate germinal
```

We use `uv` to speed up the installation process. Subsequent `pip install` commands will use `uv` but feel free to skip this step and install with `pip` normally.
#### 1b. Install uv

```bash
pip install uv
```

---

## 2. Install Core Packages

```bash
uv pip install pandas matplotlib numpy biopython scipy seaborn tqdm ffmpeg py3dmol \
  chex dm-haiku dm-tree joblib ml-collections immutabledict optax cvxopt mdtraj colabfold ipsae
```

---

## 3. Install ColabDesign and PyRosetta

> **Note:** Make sure you are in the **Germinal root directory** before running this.

```bash
# ColabDesign (editable install)
uv pip install -e colabdesign

# PyRosetta
uv pip install pyrosetta-installer
python -c 'import pyrosetta_installer; pyrosetta_installer.install_pyrosetta()'
```

---

## 4. Install Torch, Chai, and IgLM

```bash
uv pip install iglm torchvision==0.21.* chai-lab==0.6.1 \
  torch==2.6.* torchaudio==2.6.* torchtyping==0.1.5 torch_geometric==2.6.*
```

> **Note:** ignore colabfold dependency errors

---

## 5. Install Project in Editable Mode

```bash
uv pip install -e .
```

> **Note:** `uv pip install -e .` installs [`ariax-formers>=1.1.1`](https://github.com/cytokineking/ariax-formers) by default for automatic AF2-Multimer acceleration (`afm_af2=auto`; first-run CUDA compilation requires `nvcc` 12.4+, `g++`, and `python3-dev`).
> To opt out at install time, run `GERMINAL_NO_ARIAX_FORMERS=1 uv pip install -e .` (or `--no-deps`); to disable at runtime, pass `afm_af2=false` or set `AFM_DISABLE=1`.
> `ariax-formers` is distributed under [`LicenseRef-AriaxBio-SAL-1.2`](https://github.com/cytokineking/ariax-formers/blob/main/LICENSE) (see also [`AGENTS.md`](https://github.com/cytokineking/ariax-formers/blob/main/AGENTS.md)).

---

## 6. Ensure Dependency Compatibility

To resolve version mismatches, install the following pinned versions:

```bash
uv pip install jax==0.5.3
uv pip install dm-haiku==0.0.13 
uv pip install hydra-core omegaconf
uv pip install "jax[cuda12_pip]==0.5.3" -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
uv pip install ablang2 --no-deps
uv pip install rotary_embedding_torch --no-deps 
```

