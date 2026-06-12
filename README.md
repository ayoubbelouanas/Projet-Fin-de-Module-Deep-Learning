# Deep Learning Project — MLP, CNN & RNN with PyTorch

> **Projet académique — EMSI | Semestre 8 | 2025-2026**  
> Étude théorique et expérimentale de trois architectures fondamentales en Deep Learning, implémentées avec **PyTorch** sur des jeux de données de complexité croissante.

---

## Idée Générale du Projet

L'objectif de ce projet est de comprendre en profondeur les mécanismes internes des trois grandes familles d'architectures neuronales, en articulant **théorie mathématique** et **validation expérimentale** :

| Architecture | Biais Inductif | Dataset | Tâche |
|---|---|---|---|
| **MLP** (Perceptron Multicouche) | Aucun — Approximateur universel | Breast Cancer Wisconsin | Classification binaire (Malin / Bénin) |
| **CNN** (Réseau Convolutif) | Localité + Invariance par translation | MNIST | Reconnaissance de chiffres (0–9) |
| **RNN / LSTM / GRU + Seq2Seq** | Causalité temporelle | Tatoeba (EN→FR) | Traduction automatique |

Chaque chapitre suit une progression logique :
1. **Fondements théoriques** avec formules mathématiques (backpropagation, convolution 2D, BPTT, portes LSTM/GRU...)
2. **Implémentation PyTorch** pas à pas (deux versions d'architecture, initialisation, entraînement, sauvegarde)
3. **Études expérimentales** comparatives (stratégies d'init, variantes architecturales, gradient clipping, Beam Search...)
4. **Visualisations** (courbes de perte, matrices de confusion, feature maps, normes L2 du gradient...)
5. **Interprétations académiques** et **synthèse** de chaque partie

---

## 📁 Structure du Dépôt

```
deep-learning-project/
│
├── 📓 DL_MLP.ipynb                     # Chapitre I — Perceptron Multicouche
├── 📓 DL_CNN.ipynb                     # Chapitre II — Réseau Convolutif
├── 📓 DL_RNN.ipynb                     # Chapitre III — RNN / LSTM / GRU / Seq2Seq
│
│
├── 📄 Rapport_DL_EMSI.pdf             # Rapport académique complet (Word)
│   └── → Théorie + Expériences + Figures + Tables interactives + Références
│
└── 📖 README.md                        # Ce fichier
```

---

##  Contenu des Notebooks

### `DL_MLP.ipynb` — Perceptron Multicouche
- **Section 1** : Concepts fondamentaux PyTorch (`nn.Module`, `state_dict`, `autograd`, device)
- **Section 2** : Préparation des données (Breast Cancer Wisconsin, `StandardScaler`, split 70/15/15)
- **Section 3** : Deux implémentations — `nn.Sequential` vs classe personnalisée `nn.Module`
- **Section 3b** : Comparaison expérimentale Sequential vs Classe (accuracy, temps, #paramètres)
- **Section 4** : Inspection des paramètres (`named_parameters()`, `state_dict()`)
- **Section 5** : 3 stratégies d'initialisation — Constante, Gaussienne, Xavier (Glorot)
- **Section 5b** : Courbes de perte par époque + tableau détaillé (accuracy, F1, rappel, temps)
- **Section 6** : Sauvegarde et rechargement du meilleur modèle (`torch.save` / `load_state_dict`)
- **Section 7** : Vérification cohérence device (CPU/GPU/MPS)
- **Section 8** : Évaluation finale (accuracy, précision, rappel, F1, matrice de confusion)
- **Synthèse** : Analyse académique des limites du MLP et des perspectives

### `DL_CNN.ipynb` — Réseau de Neurones Convolutif
- **Section 1** : Pourquoi le MLP est inadapté aux images + idées fondatrices des CNN
- **Section 2** : Calculs manuels de dimension (formule `O = ⌊(I−K+2P)/S⌋ + 1`)
- **Section 3** : Implémentation manuelle — corrélation croisée 2D, Max-Pooling, Avg-Pooling
- **Section 4** : Comparaison avec PyTorch (`nn.Conv2d`, `nn.MaxPool2d`)
- **Section 4b** : Benchmark de performance manuel vs PyTorch (temps de calcul)
- **Section 5** : Architecture LeNet-5 inspirée de LeCun (1998)
- **Section 6** : Étude expérimentale de 6 variantes architecturales (Padding, Stride, Pooling, filtres, Conv 1×1)
- **Section 6b** : Graphique comparatif Accuracy vs #Paramètres pour toutes les variantes
- **Section 7** : Visualisation et interprétation des Feature Maps (Conv1 et Conv2)
- **Section 7b** : Feature Maps Conv2 (représentations abstraites)
- **Section 8** : Comparaison globale MLP vs LeNet vs CNN Moderne (Batch Norm + Dropout)
- **Section 8b** : Courbes d'entraînement sur 5 époques + tableau récapitulatif final
- **Synthèse** : Impact de BatchNorm, Dropout, partage des poids

### `DL_RNN.ipynb` — Réseaux Récurrents & Seq2Seq
- **Section 4** : Préparation des données Tatoeba (tokenisation, vocabulaire, DataLoader)
- **Section 5** : Implémentation successive — RNN Simple, LSTM, GRU
- **Section 6** : Comparaison théorique (architecture, portes, avantages/limites)
- **Section 6b** : Entraînement comparatif RNN/LSTM/GRU (perte, perplexité, temps, #paramètres)
- **Section 6c** : Démonstration du Gradient Clipping (SGD instable → normes L2 → visualisation)
- **Section 7** : Architecture Seq2Seq Encodeur-Décodeur avec Teacher Forcing
- **Section 8** : Stratégies de décodage — Greedy vs Beam Search (k=3, k=5)
- **Section 9** : Évaluation BLEU sur 500 phrases
- **Section 9b** : Comparaison BLEU Greedy vs Beam k=3 vs Beam k=5 + graphique
- **Tableau récapitulatif** : Synthèse complète (perplexité, BLEU, temps, paramètres)
- **Synthèse** : Analyse du vanishing gradient, Teacher Forcing, Beam Search

---

##  Résultats Clés

| Modèle | Dataset | Métrique | Résultat |
|---|---|---|---|
| MLP (Xavier, Adam) | Breast Cancer Wisconsin | Accuracy / Recall | **98.84% / 100%** |
| LeNet-5 (1998) | MNIST | Accuracy (5 ép.) | **98.75%** |
| CNN Moderne (BN+Drop) | MNIST | Accuracy (5 ép.) | **98.92%** |
| GRU Seq2Seq | Tatoeba EN→FR | Score BLEU | **46.70 / 100** |

---

##  Technologies Utilisées

```
Python 3.x
PyTorch >= 2.0
torchvision
scikit-learn
matplotlib / seaborn
numpy
nltk (BLEU score)
```

### Installation des dépendances

```bash
pip install torch torchvision scikit-learn matplotlib seaborn numpy nltk
```

---

## ▶ Lancer les Notebooks

```bash
# Cloner le dépôt
git clone https://github.com/<username>/deep-learning-project.git
cd deep-learning-project

# Lancer Jupyter
jupyter notebook
```

Ouvrir ensuite les notebooks dans l'ordre recommandé :
1. `DL_MLP.ipynb`
2. `DL_CNN.ipynb`
3. `DL_RNN.ipynb`

> **Note :** Le notebook RNN télécharge automatiquement le dataset Tatoeba lors de la première exécution. Le notebook CNN télécharge MNIST via `torchvision.datasets`.

---

## 📊 Rapport Académique

Le fichier **`Rapport_DL_EMSI.docx`** est un rapport académique complet (~40 pages) comprenant :
- 📐 Théorie mathématique détaillée (backpropagation, BPTT, portes LSTM/GRU, convolution...)
- 📈 Toutes les figures et tableaux de résultats avec interprétations
- 📚 15 références bibliographiques (LeCun 1998, Hochreiter 1997, Vaswani 2017...)


---

## 📚 Références

- LeCun, Y. et al. (1998). *Gradient-based learning applied to document recognition.* IEEE.
- Hochreiter, S. & Schmidhuber, J. (1997). *Long Short-Term Memory.* Neural Computation.
- Cho, K. et al. (2014). *Learning Phrase Representations using RNN Encoder-Decoder.* EMNLP.
- Glorot, X. & Bengio, Y. (2010). *Understanding the difficulty of training deep feedforward neural networks.* AISTATS.
- Ioffe, S. & Szegedy, C. (2015). *Batch Normalization.* ICML.
- Vaswani, A. et al. (2017). *Attention is All You Need.* NeurIPS.
- Paszke, A. et al. (2019). *PyTorch: An Imperative Style Deep Learning Library.* NeurIPS.

---

