# Notebooks

## The training notebook: `kaggle_train.ipynb`

This is the notebook to run on Kaggle. It trains one model with one seed,
then evaluates it, profiles it, and runs the Grad-CAM / Grad-CAM++ /
EigenCAM IoU check. One run per session. Repeat it for all 9 runs:
efficientnet, vit and hybrid, each with seeds 42, 123 and 2026.

## How to run it on Kaggle, step by step

1. Make a free Kaggle account at kaggle.com, if you do not have one.
2. Upload the `skin-lesion-fyp` folder to Kaggle first. Two ways work:
   - Attach it as a dataset to the notebook, or
   - Upload it with the notebook file upload.
   If the folder has `research/data/split_manifest.csv` already built, the
   notebook uses it. If not, the notebook tries to build the data and stops
   with clear instructions if a manual download is needed.
3. Create a new Kaggle notebook and open `kaggle_train.ipynb` in it
   (upload the file into the notebook, or paste it in).
4. Turn the GPU on: Settings (right panel) -> Accelerator -> GPU T4 or P100.
   Training without a GPU is not practical.
5. Turn the internet on: Settings -> Internet -> on. The notebook installs
   packages and downloads pretrained weights from timm.
6. In the settings cell at the top, set only these two lines:
   - `MODEL = "hybrid"` (choices: `"efficientnet"`, `"vit"`, `"hybrid"`)
   - `SEED = 42` (choices: `42`, `123`, `2026`)
7. Press Run All. The notebook runs, in order: install, GPU check, data
   check, tiny pilot, training, evaluation, profiling, explainability,
   figures (if the module is there), and save outputs.
8. Before the session ends, download the output folder from the Kaggle
   output panel. It is saved under `output/<model>-seed<seed>/` and holds
   the run folder (config, history, best checkpoint, test metrics), the
   profile, the explain outputs, and the figures. Kaggle deletes session
   files afterwards, so download them every time.
9. Repeat for the next model and seed. Change only MODEL and SEED.

## Notes

- Training takes hours (up to 50 epochs, early stopping after 8 epochs
  without improvement on validation macro F1). Keep the session alive.
- Evaluation runs predictions on CPU in the current code, so that step
  takes a while. Leave it running.
- GPU time on Kaggle is free but limited to about 30 hours a week. Do not
  re-run a finished run. A run folder that already has `best.pt` and
  `test_metrics.json` is done.
- The test set is used once, after training is locked. Never tune on it.
- The figures step needs `src/lesion_fyp/figures.py`. If that file is not
  in the repo copy yet, the notebook prints a note and skips the figures.
  The training, evaluation, profile and explain outputs are still saved,
  and the figures can be generated from the saved run folder later.
- The ISIC 2019 download needs a manual step if no manifest exists yet:
  download the training images and labels from
  https://challenge.isic-archive.com/data/#2019, place them in
  `research/data/raw`, then run
  `python research/scripts/download_isic2019.py --verify-only` and build
  `research/data/manifest.csv` (see `research/data/README.md`).

## Other notebooks in this folder

- `kaggle_train_starter.ipynb` - the original 5-cell starter. It only runs
  the pilot and has the train command commented out. Use
  `kaggle_train.ipynb` instead.
- `01_dataset_audit.ipynb` - dataset audit.
- `03_gradcam_iou.ipynb` - Grad-CAM IoU work.
