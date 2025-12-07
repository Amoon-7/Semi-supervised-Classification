for augmentation in crop_color crop color; do
  for dataset in CIFAR100 CIFAR10; do
    echo "[run_simclr.sh] dataset=$dataset, augmentation=$augmentation"
    python3 -m simclr.simclr_pipeline \
      --dataset "$dataset" \
      --augmentation "$augmentation" \
      --model_dir "./experiments/models/simclr/$dataset/aug_$augmentation" \
      --plot_dir "./experiments/plots/simclr/$dataset/aug_$augmentation"
  done
done
