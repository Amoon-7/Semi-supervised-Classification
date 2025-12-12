# Classification d'Images par Semi-Supervision
Dans un contexte de classification d’images où les données annotées sont limitées, les méthodes auto-supervisées constituent une alternative prometteuse pour apprendre des représentations visuelles efficaces sans supervision explicite. Ce travail étudie la pertinence de SimCLR pour l’apprentissage d’un encodeur sur CIFAR-10 et CIFAR-100, en le comparant à un autoencodeur et à un modèle supervisé classique. Nous analysons la qualité des embeddings générés ainsi que leurs performances dans deux protocoles d’évaluation : encodeur gelé et fine-tuning. Les résultats montrent que SimCLR apprend des représentations riches sémantiquement, et qu’il dépasse le modèle supervisé lorsque la quantité de labels est faible. Enfin, après fine-tuning, SimCLR atteint des performances proches du régime pleinement supervisé, ce qui confirme son efficacité dans le cadre semi-supervisé.

## Structure générale du dépôt
- `models` : définit les modèles de base utilisées, notamment l'encodeur de features, le classifieur, et le décodeur (utilisé par l'autoencodeur).
- `experiments` : contient les pipelines d'entraînement, ainsi que le notebook d'évaluation des augmentations. Chaque pipeline contient :
    - `config.json` pour la configuration des hyperparamètres et le mode d'exécution;
    - `run.py` pour lancer la pipeline;
    - `model.py` eventuellement pour les définitions plus spécifiques des modèles.
- `results` : contient les plots et tables de résultats.
- `data.py` : implémente les `DataLoaders` pour les datasets utilisés ainsi que les différentes augmentations.

## Comment lancer les expériences
1. Modifiez le fichier `config.json` approprié avec les hyperparamètres désirés. Definissez le mode désirée à partir du paramètre `clf_mode` : `none`, `frozen`, `finetune`, `aug_eval`
2. Lancez `python3 -m experiments/{pipeline désirée}/run.py`
3. Attendez...