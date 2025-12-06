for lp in 100 75 50 25; do
  for dataset in CIFAR100 CIFAR10; do
    echo "[run_simclr.sh] dataset=$dataset, lp=$lp"
    python3 -m simclr.simclr_pipeline \
      --dataset "$dataset" \
      --label_percentage "$(echo "$lp / 100" | bc -l)" \
      --model_dir "./experiments/models/simclr/$dataset/lp$lp" \
      --plot_dir "./experiments/plots/simclr/$dataset/lp$lp"
  done
done
