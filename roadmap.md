
# **Semi-Supervised Classification**

## **Objectifs**

* Implémenter from scratch un pipeline complet de contrastive learning(SimCLR).
* Comparer la qualité des représentations apprises par différentes méthodes :

  * SimCLR
  * CNN supervisé
  * Autoencoder
* Évaluer l’apport du **fine-tuning** et de la quantité de labels disponibles.


## **Roadmap du Projet**
**1. Préparation du dataset**

1. **Split du dataset**

   * Train / Test

2. **Préprocessing**

   * Augmentations fortes (SimCLR)
   * Augmentations faibles (pour CNN supervisé et Autoencoder)

3. **Comparaison des expériences :**
   Comparer les extracteurs de features avec  la même head MLP pour toutes les expériences

---

## **2. Méthodes évaluées**

### **SimCLR**

* Extraction de features avec l’encoder SimCLR
* Deux expériences :

  * **Classification SimCLR frozen** : encoder gelé, entraînement uniquement de la classification head
  * **Fine-tuning SimCLR** : entraînement encoder + head


### **CNN entièrement supervisé**

Pipeline :

1. Entraîner un modèle CNN supervisé complet
2. Retirer sa classification head
3. Geler l’encoder et connecter **la même MLP head que SimCLR**
4. Entraîner uniquement la head pour une comparaison directe *features CNN supervisées vs SimCLR*.

* Version **fine-tuned** (on entraîne encoder + head)

### **Autoencoder**

* Conserver uniquement l’**encoder**
* Brancher la même classification head (MLP)
* Deux variantes :

  * Encoder gelé
  * Fine-tuning complet (encoder + head)

---

# **Tableau global de comparaison**

Comparer la qualité des représentations :

| Méthode                     | Encoder utilisé        | Frozen ? | Fine-tuned ? | Acc Test | F1 | Balanced Acc | Notes |
| --------------------------- | ---------------------- | -------- | ------------ | -------- | -- | ------------ | ----- |
| SimCLR – Frozen             | SimCLR encoder         | Oui      | Non          | …        | …  | …            |       |
| SimCLR – Fine-tuned         | SimCLR encoder         | Non      | Oui          | …        | …  | …            |       |
| CNN supervised – Frozen     | CNN supervised encoder | Oui      | Non          | …        | …  | …            |       |
| CNN supervised – Fine-tuned | CNN supervised encoder | Non      | Oui          | …        | …  | …            |       |
| Autoencoder – Frozen        | AE encoder             | Oui      | Non          | …        | …  | …            |       |
| Autoencoder – Fine-tuned    | AE encoder             | Non      | Oui          | …        | …  | …            |       |

---

# ** Rapport**

Le rapport devra inclure :

1. **Comparaison des résultats**

   * SimCLR vs CNN supervisé vs Autoencoder
2. **Impact du fine-tuning**

   * Gains relatifs par rapport au frozen
3. **Performance selon la quantité de labels**

   * Courbes learning withlabels
4. **Visualisations**

   * t-SNE / UMAP des embeddings
   * Matrices de confusion
   * Courbes d’apprentissage
   * Scores par classe
...

## **Évaluation**

* Soutenance : **15 minutes + questions**
* Documents à rendre :

  * Slides de présentation
  * Code complet
  * Rapport scientifique (8 pages, format article) incluant :

    * Introduction
    * Méthodes
    * Expériences
    * Résultats
    * Conclusion

*Rendu : fin de semaine de la soutenance.*

---

# **Structure de code propre**

```
experiments/
    simclr/
        pretrain_simclr.py
        classify_frozen.py
        finetune.py
    cnn_supervised/
        train_full.py
        extract_encoder.py
        classify_frozen.py
        finetune.py
    autoencoder/
        pretrain_ae.py
        classify_frozen.py
        finetune.py
common/
    dataset.py
    augmentations.py
    model_heads.py
    utils.py
results/
    tables/
    plots/
```
