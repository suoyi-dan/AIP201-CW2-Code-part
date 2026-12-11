# AIP201TC Deep Learning — Coursework 2

Student ID: 2472579. Track A: Oxford-IIIT Pet, 37 breed classes.

## Contents

- Report/: compiled English PDF, main.tex, verified bibliography, the supplied unmodified IEEEtran class/style, and vector figures. The submitted PDF was compiled on Overleaf with pdfLaTeX and BibTeX (TeX Live 2026). Recompile main.tex using the same tools.
- Code/: two executed training notebooks, a complete final-evaluation notebook, exactly one standalone inference notebook, the shared cw2 package, raw-data pipeline code, metadata, saved checkpoints and run evidence.
- Code/results/: six-run results, per-class statistics, paired significance/duplicate sensitivity analysis, performance measurements and a genuine 20-case visual audit table.

No full image dataset, virtual environment, download cache or temporary verification checkpoint is included. The single supplied example comes from the training split and is documented in Code/samples/source.json.

## Environment

Experiments used Python 3.13, torch 2.7.0+cu126, torchvision 0.22.0+cu126 and one NVIDIA RTX 4090 D. Select a suitable CPU/CUDA PyTorch build for the marking machine. Install requirements.txt once into the chosen Python environment. This is environment setup, not a dependency on a training notebook.

```powershell
cd Code
python -m pip install -r requirements.txt
```

## Exactly one standalone single-image inference notebook

From the Code directory, run the following command with no source-code editing. The generic notebook executor uses the launching Python environment and keeps inference entirely inside the single submitted notebook:

```powershell
python -m cw2.notebooks inference.ipynb --output inference.executed.ipynb --timeout 600
```

The defaults are runs/frozen_seed42/best.pt and samples/example.jpg. The generated notebook prints the predicted breed and softmax confidence in readable English. It does not download weights, read a dataset manifest, or need any variable from a training notebook. The checkpoint contains the complete trained backbone/head, ordered 37-class mapping and preprocessing specification. Confidence is not a calibrated probability of correctness.

For a different image or the scratch checkpoint, set environment variables before the same command:

```powershell
$env:CW2_CHECKPOINT = 'runs/scratch_seed42/best.pt'
$env:CW2_INPUT = 'samples/example.jpg'
python -m cw2.notebooks inference.ipynb --output inference.executed.ipynb --timeout 600
```

Input accepts PNG/JPEG image files. Paths are resolved relative to Code, without any personal absolute directory. The notebook executor starts the current Python directly; no user-specific kernel registration is needed. The submitted inference notebook already contains output from a fresh-kernel execution with the included final checkpoint and example.

## Training methods and evidence

01_train_scratch.ipynb explicitly implements a standard ResNet-18 with random initialization and trains all 11,195,493 parameters. 02_train_frozen.ipynb loads the official ResNet18_Weights.IMAGENET1K_V1 backbone and trains only a new 512-to-37 linear head (18,981 parameters). BatchNorm statistics remain fixed in the frozen backbone. Both use global average pooling, the same frozen split and the same explicit ImageNet preprocessing. This is a comparison of established strategies, not a new architecture.

The official source checkpoint is resnet18-f37072fd.pth from https://download.pytorch.org/models/resnet18-f37072fd.pth. Its full SHA256 is recorded in every frozen run config. The original ImageNet checkpoint is unnecessary for inference because all trained tensors are submitted. Rerunning frozen training requires downloading that official file through cw2.weights.ensure_weights; no dataset wrapper or HuggingFace Hub is used.

Training uses Adam, learning rate 0.001, weight decay 0.0001, batch size 32, cross entropy, 60 scratch epochs and 30 frozen epochs, with no scheduler. The lowest validation loss selects the checkpoint, with earlier epochs winning ties. All seeds 42/43/44 keep the split seed at 42. Python/NumPy/torch and fresh loader generators are seeded. config.json, history.json and best.pt are retained under runs/<method>_seed<seed>/; test/ contains the corresponding sample-level predictions and metrics. Existing runs are never overwritten.

The two main training notebooks contain executed seed-42 records. executed_notebooks/ retains all six runs. Code/run_experiments.py reproduces the seed schedule through fresh Jupyter kernels; use python run_experiments.py --seeds 42 43 44 --output-root runs_reproduction --executed-root executed_reproduction for a new run rather than replacing evidence. Training code is included for review; standalone inference is the marking entry point.

## Data pipeline and reproducible membership

The active keep_11 manifest contains 2,922 training, 730 validation and 3,669 test images. Of eleven reviewed candidates, eight enter training and three are quarantined. Official test membership is preserved. Three hundred or eight hundred augmented views must never be described as new independent samples.

data_metadata/ contains paths/labels/splits/hashes and reviewed decisions, not image data. prepare_from_raw.py parses the supplied archive annotations independently and rebuilds the active images using the frozen reviewed manifest. RGB conversion, white alpha compositing, EXIF handling, PNG repair, canonical pixel checks and split isolation are explicit.

To rebuild from the original two archives, place them in a local raw_data directory and run from Code, choosing a new output directory:

```powershell
python prepare_from_raw.py --source raw_data --metadata data_metadata --output ../oxford_versions/keep_11
```

No download is performed. The output path is the default relative DATA_ROOT in the training notebooks. The supplied raw archives have sizes 791,918,971 bytes and 19,173,078 bytes. data_pipeline/audit_oxford.py and prepare_oxford.py additionally retain the original audit, perceptual-hash candidate logic and grouped stratified splitting implementation; reviewed_pairs.csv preserves the human-reviewed decisions. The frozen manifest fixes the exact experiment membership, including the eight reviewed training additions. The three quarantined images are not needed by the Dataset or inference.

Training uses RandomResizedCrop(224), scale=(0.5,1.0), ratio=(0.75,1.3333333333), bicubic interpolation, horizontal flip p=0.5 and antialiasing. Evaluation uses short-side 256, center crop 224 and bilinear interpolation. Both normalize with mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225), after division by 255. Evaluation and inference share the exact transform function.

## Evaluation interpretation

03_final_evaluation.ipynb and cw2/analysis.py implement full-test Accuracy/Macro-F1, three-seed mean/sample SD, cat/dog breakdown, a 3,661-image deduplicated sensitivity calculation, and paired photo-aware inference. The primary seed-42 exact McNemar test uses unique photographs; a 10,000-resample paired photo-group bootstrap quantifies the full-test accuracy difference. This is one prespecified primary hypothesis with no multiple-comparison correction. Per-breed/subgroup summaries are descriptive.

The 20-case audit deliberately samples ten cat and ten dog errors across confidence ranks. Each row records observed evidence, category and a specific improvement. Frequencies characterize those cases, not the whole error population. Class-contribution maps are coarse score decompositions, not causal explanations. Feature prototypes use training representations only. Raw review sheets remain outside the submitted package to avoid copying an image dataset.

Matched controls are architecture, data membership, transforms, head and loss. Initialization source, trainable scope and epoch budget differ. Results therefore compare complete learning strategies rather than isolating a pure pretraining effect. Timing excludes upstream ImageNet training; fewer trainable parameters do not automatically yield lower inference latency. analysis_plan.json and configuration_frozen.json record these choices before final test analysis.

## Sources and attribution

The model design is based on He et al., CVPR 2016; transfer-learning motivation on Yosinski et al., NeurIPS 2014; the dataset on Parkhi et al., CVPR 2012; class activation maps on Zhou et al., CVPR 2016. Full references and discussion appear in the paper. The network differs from the student's CW1 784-128-10 MLP and two-layer 16/32-channel CNN.

## Candidate-retention sensitivity experiment

Section IV-B and Figure 1(c,d) repeat the same two strategies for the delete_11 data version. The comparison removes eight active training images (2,922 to 2,914); three other candidates were already quarantined. Validation/test membership and hyperparameters remain fixed. Three-seed mean accuracy changes from 55.62% to 52.59% for scratch and from 89.69% to 89.50% for frozen features. The frozen changes vary in direction across seeds. This is an exploratory robustness check after the main analysis, not a data-policy selection by test accuracy.

Code/experiments/delete_11/ includes both training notebooks, all six executed training notebooks, the executed comparison notebook, full checkpoints, per-image predictions, model/training code and frozen metadata. No second inference notebook is included; Code/inference.ipynb remains the only marking entry point and defaults to the original keep_11 checkpoint. The experiment's comparison notebook uses Code/ as its keep_11 reference. Figure source data are also retained under Code/results/retention_sensitivity/ and Code/results/figure_retention_source.csv.

To rebuild delete_11 independently, run the following from Code/experiments/delete_11/, with the original archives in Code/raw_data/:

```powershell
python prepare_from_raw.py --source ../../raw_data --metadata data_metadata --output ../../../oxford_versions/delete_11
```

To reproduce its three seeds without replacing saved evidence, run from that experiment folder:

```powershell
python run_experiments.py --seeds 42 43 44 --output-root runs_reproduction --executed-root executed_reproduction
```

Plotting all panels in Code/report/figures/ requires no image dataset: from Code, run python create_figures.py.

## Portable reproduction

All configured project, data, checkpoint and output paths are relative to the project or the documented working directory. Paths derived at runtime using `Path(__file__).resolve()` identify the script's current location; they do not encode a user name or a fixed drive. Notebook discovery searches the launch folder and its parents, including a `Code` child. It does not search the Python installation for another copy of the project. Launch each experiment from its own folder.

The batch runner starts fresh kernels using the same `sys.executable` as the launching command. Editable training notebooks default to inspection mode; the batch runner deliberately enables training. The executed notebooks are historical experiment records, not templates for overwriting submitted runs.

The tested environment is Python 3.13.3 on Windows x64, PyTorch 2.7.0+cu126 and torchvision 0.22.0+cu126. `requirements-tested-windows.txt` pins the 64 required packages and their transitive dependencies in the verified environment. For that environment, install with:

```powershell
python -m pip install -r requirements-tested-windows.txt
```

For other platforms or CPU-only use, select a compatible PyTorch build and use `requirements.txt`. `environment_verified.json` records the verified versions. Cross-platform training is a new numerical environment, even when the source code and seeds are identical.

From `Code`, rebuild the main data version from the two supplied archives and run all six training jobs into new directories:

```powershell
python prepare_from_raw.py --source raw_data --metadata data_metadata --output ../oxford_versions/keep_11
python run_experiments.py --seeds 42 43 44 --data-root ../oxford_versions/keep_11 --output-root runs_reproduction --executed-root executed_reproduction
python reproduce_results.py --runs runs_reproduction --output results_reproduction --data-root ../oxford_versions/keep_11
```

Place the original `images.tar.gz` and `annotations.tar.gz` in `Code/raw_data` before the first command. Existing prepared data or output directories are protected: use another output name rather than deleting submitted evidence. Raw archive sizes and full SHA256 values are verified against `data_metadata/source_archives.json`; canonical image hashes and exact frozen split membership are then checked. The official pretrained checkpoint is also verified using its complete SHA256, not just a filename prefix.

To independently recalculate statistics from the submitted predictions without images or retraining, run from `Code`:

```powershell
python reproduce_results.py --runs runs --output results_recheck
```

For the delete-11 version, run from `Code/experiments/delete_11`:

```powershell
python prepare_from_raw.py --source ../../raw_data --metadata data_metadata --output ../../../oxford_versions/delete_11
python run_experiments.py --seeds 42 43 44 --data-root ../../../oxford_versions/delete_11 --output-root runs_reproduction --executed-root executed_reproduction
python reproduce_results.py --runs runs_reproduction --output results_reproduction --data-root ../../../oxford_versions/delete_11
```

The same independent result-check command also works in that experiment folder. To regenerate the submitted figures and LaTeX from the saved main evidence, run `python create_figures.py` followed by `python write_report.py` from `Code`. The latter copies the submitted IEEE class, bibliography style and reference database into the generated `Code/report` folder. Compile its `main.tex` with pdfLaTeX and BibTeX. Raw-image review sheets require rebuilt images. Existing categorized review annotations are protected; generating sheets for a new audit requires a new `--output` directory and fresh visual review.

Training fixes Python, NumPy and torch seeds, DataLoader generators, the frozen split, configuration and minimum-validation-loss selection. The photo-group bootstrap fixes seed 2026. cuDNN deterministic mode is enabled and benchmarking disabled, as in the original experiment. These controls support rerunning the method and recalculating saved evidence; they do not guarantee bit-for-bit retraining or identical latency across different hardware, drivers or library versions. Saved checkpoints permit inference without retraining or downloading original pretrained weights.
