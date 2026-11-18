#!/bin/bash
#SBATCH -A mscaispod2026
#SBATCH -p normal
#SBATCH --gres=gpu:1
#SBATCH -t 01:00:00
#SBATCH -J ufd_scores
#SBATCH -o ufd_scores_%j.log

cd ~/UniversalFakeDetect
PY=/home/rsunba/.conda/envs/ufd/bin/python
R=/project/mscaispod2026/rsunba/GenImage_raw/GenImage
CAL=/project/mscaispod2026/rsunba/GenImage_raw/calib_hf/imagenet_ai_0419_sdv4/train

run () {  # 用法: run <输出名> <真图目录> <假图目录> <max_sample>
  echo "=== $1  (max_sample=$4)"
  SCORE_OUT=scores/$1.npz $PY validate.py \
    --arch=CLIP:ViT-L/14 --ckpt=pretrained_weights/fc_weights.pth \
    --result_folder=genimage_$1 --data_mode ours --max_sample $4 \
    --real_path $2 --fake_path $3
}

for g in imagenet_ai_0419_biggan imagenet_ai_0419_sdv4 imagenet_ai_0419_vqdm \
         imagenet_ai_0424_wukong imagenet_ai_0508_adm imagenet_glide imagenet_midjourney; do
  run val_$g $R/$g/val/nature $R/$g/val/ai 6000
done
run val_imagenet_ai_0424_sdv5 $R/imagenet_ai_0424_sdv5/val/nature $R/imagenet_ai_0424_sdv5/val/ai 8000
run calib_sdv4 $CAL/nature $CAL/ai 2500
