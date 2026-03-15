# MDM Ori on HumanML3D 272

This repository is an **unofficial implementation** of **Human Motion Diffusion Model** (Guy Tevet et al., arXiv:2209.14916) for the **272-dim HumanML3D representation**.

## Structure

- `MDM_ori.py`: MDM denoiser and DDPM wrapper
- `dataset.py`: HumanML3D 272 generation dataset and dataloader
- `train_mdm.py`: training entry point
- `eval_mdm_with_evaluator.py`: evaluation entry point
- `download_dataset.py`: downloads the dataset to `./humanml3d_272`
- `evaluator/`: evaluator-related code

## Usage

### 1. Download the dataset

```bash
python download_dataset.py
```

### 2. Train

```bash
python train_mdm.py \
  --dataset_name t2m_272 \
  --batch_size 64 \
  --epochs 100 \
  --save_dir ./checkpoints_mdm_ori
```

### 3. Evaluate

```bash
python eval_mdm_with_evaluator.py \
  --mdm_ckpt ./checkpoints_mdm_ori/best.pth \
  --evaluator_bundle ./evaluator/evaluator_272_src.pth
```
