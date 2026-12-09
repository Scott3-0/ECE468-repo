FINAL PROJECT 2 — DEEP-LEARNING SUPER-RESOLUTION
===============================================

One-folder course package | Required s=4: 100 points | Optional s=8: up to 50 bonus
Maximum possible score: 150 points

1. WHAT YOU DOWNLOAD AND WHERE IT GOES
--------------------------------------
Put all course files directly in a single folder named Final_Project_2.
The all-in-one course ZIP, if used, extracts into this folder without any
secondary builder-kit archive or pre-generated image-pair ZIP.

    Final_Project_2/
      Final_Project_2_Superresolution.docx     Assignment and rubric
      README.txt                              This consolidated guide
      images.zip                              Original BSD500 JPEGs (KEEP ZIPPED)
      build_bsds500_sr_pairs.py              One-time HDF5 dataset builder
      Final_project2_Super_resolution.ipynb   PyTorch starter
      Final_project2_Super_resolution_MATLAB.m MATLAB starter
      Data/                                   Created by builder
        training_pairs.h5
        test_pairs.h5
      results/                                Created by chosen starter
        s4/                                   Required scale checkpoints, plots, CSVs
        s8/                                   Optional bonus results

The two starter programs are alternatives; choose ONE. The dataset builder is
Python for everyone, including students who choose MATLAB for model training.
DO NOT unzip images.zip; the builder reads the ZIP directly. DO NOT download
another BSD500 copy, a separate rebuild kit, Data.zip, or multipart archives.
Data/ and results/ are not included initially and need not be created by hand.

2. GENERATE THE FIXED DATASETS (RUN ONCE BEFORE TRAINING)
---------------------------------------------------------
Install Python 3.9 or newer, open a TERMINAL IN Final_Project_2 (the folder
containing this README.txt, images.zip and build_bsds500_sr_pairs.py), and run:

    python -m pip install numpy h5py Pillow
    python build_bsds500_sr_pairs.py

On systems that use python3 instead of python, use python3 in both commands.
The first command installs the dataset-builder dependencies. The second command
reads images.zip directly, generates and verifies the two HDF5 files under Data/.
No network access is needed for dataset generation after the packages are installed.
You may rerun the builder, but this OVERWRITES the HDF5 output files.
Optional exhaustive verification (also regenerates the files):

    python build_bsds500_sr_pairs.py --verify-all

If launching Python from a different working directory, change into
Final_Project_2 first; do NOT run from within Data/.

3. WHAT THE BUILDER PRODUCES
----------------------------
Source archive: genuine BSD500 images under images/{train,val,test}:
200 train + 100 val + 200 test photographs. The builder verifies these counts.

Training: combine the 300 train+val original images. From each, extract the
four fixed 256x256 corner crops; for each crop use 0/90/180/270-degree
rotations, with and without horizontal reflection: 300 x 4 x 8 = 9,600 pairs.
Test/validation: one 256x256 center crop from each of the 200 original test
images, with NO augmentation and no overlap of original source images.

All images are grayscale luminance (Y), stored as uint8 with intensity [0,255].
A given 256x256 HR crop has two aligned bicubic-downsampled LR versions:
scale s=4 -> LR 64x64; scale s=8 -> LR 32x32. The HR target is shared across
these two scales. The starter programs normalize BOTH LR and HR as float32/255.

    Data/training_pairs.h5
      /train/hr          (9600,256,256) uint8
      /train/lr_s4       (9600, 64, 64) uint8
      /train/lr_s8       (9600, 32, 32) uint8

    Data/test_pairs.h5
      /test/hr           (200,256,256) uint8
      /test/lr_s4        (200, 64, 64) uint8
      /test/lr_s8        (200, 32, 32) uint8

HDF5 order is (N,H,W). The image pair in a given split shares the same row
index in HR and LR datasets. The data builder performs shape, dtype,
augmentation and LR/HR correspondence checks. Students use the SAME fixed
HDF5 files for Baseline, Net1 and Net2; neither starter builds image pairs.

Disk/memory: allow approximately 0.6 GB for generated HDF5 data and at least
1 GB free disk space while building. MATLAB loads all 9,600 HR images as
float32, which may need several gigabytes of RAM; 16 GB system RAM is
recommended for MATLAB. These are resource estimates, not hard requirements.

4. CHOOSE A STARTER AND RUN BASELINE FIRST
------------------------------------------
Required scale s=4: 64x64 LR input -> 256x256 HR reconstruction; 100 points.
Optional scale s=8: 32x32 LR input -> 256x256 HR reconstruction; 50 bonus.
The optional scale requires its OWN trained Baseline, Net1 and Net2 models,
experiments and full report components. Results are not transferable by merely
changing s: train the scale-dependent parameters separately.

PyTorch/Jupyter:
  Install a compatible PyTorch build, Jupyter and Matplotlib, for example:

    python -m pip install torch matplotlib notebook
    python -m notebook

  Start Jupyter with the terminal CURRENT DIRECTORY = Final_Project_2. Open
  Final_project2_Super_resolution.ipynb and run cells in order. The notebook
  uses Path.cwd()/Data and Path.cwd()/results; a different working directory
  will cause the data-not-found message. Set SCALE=4 (default),
  MODEL_NAME='Baseline' (default), EXPERIMENT_ID='Baseline_ref', and run.
  The optional GPU requires CUDA-capable PyTorch and USE_GPU=True.

MATLAB:
  MATLAB R2021a or newer, Deep Learning Toolbox and Image Processing
  Toolbox (for depthToSpace2dLayer), optionally Parallel Computing Toolbox
  for GPU. Open Final_project2_Super_resolution_MATLAB.m and run from MATLAB;
  it locates Data/ relative to its own .m file. The defaults are cfg.scale=4,
  cfg.modelName='Baseline', cfg.experimentID='Baseline_ref'. CPU is default.

Exact reference Baseline at BOTH scales: three convolutions followed by ReLU
(5x5 1->64; 3x3 64->64; 3x3 64->32), then a 3x3 linear convolution 32->s^2
and pixel shuffle (depth-to-space) by s. All convolutions stride=1 with
same padding; output is a single-channel 256x256 reconstruction, no sigmoid.
Train using Adam, 10 epochs, mini-batch 64, LR=0.001, pixelwise MSE.

Students implement Net1 and Net2 as DIFFERENT architectures. For EACH
attempted scale, test at least THREE training settings for EACH improved
network, varying epochs, mini-batch size and/or learning rate. Change the
EXPERIMENT_ID/cfg.experimentID for each distinct experiment. Training with an
existing ID reloads an existing checkpoint; set FORCE_RETRAIN only when you
intentionally want to overwrite it. RESUME_TRAINING extends a saved run by
another EPOCHS epochs (or cfg.epochs in MATLAB). Keep best checkpoints.

5. METRICS, PLOTS AND SAVED RESULTS
----------------------------------
Training minimizes pixelwise MSE on unclipped predictions. For each training
and validation image i, normalized to [0,1]:

    MSE_i = mean((prediction - HR_target)^2) over all 256x256 pixels
    PSNR_i = -10 * log10(max(MSE_i, 1e-12)) in dB

Dataset mean PSNR is the ARITHMETIC MEAN of the PSNR_i values, not PSNR from
pooled dataset MSE. Raw model outputs are used for MSE/PSNR; clipping into
[0,1] is allowed ONLY when displaying a reconstruction. Each epoch evaluates
all 9,600 training pairs and all 200 validation pairs without validation
updates. Choose each model's best epoch and experiment by HIGHEST validation
mean PSNR; also report Baseline's final-epoch validation PSNR.

Both starters create results/s4/ or results/s8/ with an experiment-specific
*_latest checkpoint (to resume) and *_best checkpoint (selected weights),
history.csv, summary.json, two loss/PSNR curves, six-example visualizations,
and a three-network comparison CSV as results become available. When both
selected Net1 and Net2 models exist, the starters also produce one combined
six-example, FOUR-COLUMN figure: HR target | LR input | Net1 output | Net2
output. The SAME six validation-image indices are used in both frameworks:
0,17,41,78,120,199 (Python zero-based), corresponding to 1,18,42,79,121,200
(MATLAB one-based). Best-model source definitions must remain present for
PyTorch reloads; MATLAB best .mat files include the trained network object.

6. WHAT YOU SUBMIT (SEE WORD ASSIGNMENT FOR EXACT RUBRIC)
--------------------------------------------------------
Submit ONE ZIP containing your runnable code, reloadable BEST checkpoints
for Baseline/Net1/Net2 at EACH attempted scale, a student-authored concise
README describing software/version, execution, seeds, IDs, model files, and
ONE PDF results report with eight independent components per attempted scale:
(1) detailed Net1/Net2 architecture tables; (2) >=3 Net1 settings;
(3) >=3 Net2 settings; (4) Net1 train/validation PSNR curves;
(5) Net2 curves; (6) selection rationale/complexity analysis;
(7) six example four-column comparisons and interpretation; and
(8) full Baseline/Net1/Net2 maximum-PSNR and epoch table, plus Baseline's
final-epoch PSNR. The required ranking at each attempted scale is Net2 > Net1 > Baseline in mean PSNR.
The instructor also evaluates selected BEST checkpoints on unrevealed images.

IMPORTANT: Do NOT include images.zip, Data/, training_pairs.h5 or
test_pairs.h5 in your student submission ZIP. This provided README.txt is
for course setup; students also need their own submission README as specified
in the Word assignment. Follow the assignment for 100 required + 50 optional
bonus point distributions.

7. TROUBLESHOOTING
------------------
- Missing images.zip: confirm you are IN Final_Project_2 before running Python.
- Missing Data/training_pairs.h5: run the builder command above first.
- HDF5 filename is training_pairs.h5, NOT train_pairs.h5.
- Missing Python packages: install using the same interpreter as the builder.
- Incorrect source counts: keep images.zip unmodified; builder requires the
  exact 200/100/200 source image partition.
- PyTorch data-not-found after successful build: start Jupyter from
  Final_Project_2; check Path.cwd() in its first code cell.
- MATLAB memory exhaustion: use a computer with more available RAM; reduce
  concurrent application memory use or change the data loader to stream in
  batches while preserving full-dataset evaluation and reference settings.
- MATLAB code must be saved as Final_project2_Super_resolution_MATLAB.m (a
  simple filename without a downloaded '(1)' suffix).
