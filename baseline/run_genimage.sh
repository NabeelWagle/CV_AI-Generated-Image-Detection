#!/bin/bash
#SBATCH -J ufd_genimage
#SBATCH -p normal
#SBATCH -A mscaispod2026
#SBATCH -N 1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH --output=ufd_genimage_%j.log

PY=/home/rsunba/.conda/envs/ufd/bin/python
cd ~/UniversalFakeDetect

$PY -c "import torch; print('cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0))" || exit 1

G=/project/mscaispod2026/rsunba/GenImage_raw/GenImage

for d in $G/*/; do
  name=$(basename "$d")
  n_ai=$(ls "$d/val/ai" | wc -l)
  n_real=$(ls "$d/val/nature" | wc -l)
  n=$(( n_ai < n_real ? n_ai : n_real ))
  echo "=== $name  (max_sample=$n)"
  rm -rf genimage_$name
  $PY validate.py \
    --arch=CLIP:ViT-L/14 \
    --ckpt=pretrained_weights/fc_weights.pth \
    --result_folder=genimage_$name \
    --real_path "$d/val/nature" \
    --fake_path "$d/val/ai" \
    --data_mode ours \
    --max_sample $n \
    --batch_size 128
done
