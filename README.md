```markdown
# WIN ML 🫀

Moteur d'intelligence artificielle pour la détection d'anomalies vitales (chutes, arrêts cardiaques, détresse) à partir de données de bracelets connectés.

> 🚧 **Phase actuelle** : Développement du noyau ML sur données synthétiques avant intégration hardware.

---

## 🎯 Objectif

Ce projet vise à créer un modèle capable de détecter en temps réel des situations critiques à partir de signaux biométriques (rythme cardiaque, accélération, etc.), sans nécessiter d'action manuelle de l'utilisateur.

---
# 🫀 Viral Signs AI (viral-signs-ai)

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.x-150458?style=for-the-badge&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.26%2B-013243?style=for-the-badge&logo=numpy&logoColor=white)
# 🫀 Viral Signs AI (viral-signs-ai)

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.x-150458?style=for-the-badge&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.26%2B-013243?style=for-the-badge&logo=numpy&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-2EA44F?style=for-the-badge)

Moteur d'intelligence artificielle pour la détection d'anomalies vitales (chutes, arrêts cardiaques, détresse) à partir de données de bracelets connectés.

> 🚧 **Phase actuelle** : noyau ML sur données synthétiques avant intégration hardware.

---

## 🧪 Aperçu
# 🫀 Viral Signs AI (viral-signs-ai)

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.x-150458?style=for-the-badge&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.26%2B-013243?style=for-the-badge&logo=numpy&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-2EA44F?style=for-the-badge)

Moteur d'intelligence artificielle pour la détection d'anomalies vitales (chutes, arrêts cardiaques, détresse) à partir de données de bracelets connectés.

> 🚧 **Phase actuelle** : noyau ML sur données synthétiques avant intégration hardware.

---

## 🧪 Aperçu

> *(Ajoute une capture d’écran ou un GIF)*

![Aperçu](./screenshots/app-preview.png)

---
# 🫀 Viral Signs AI (viral-signs-ai)

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.x-150458?style=for-the-badge&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.26%2B-013243?style=for-the-badge&logo=numpy&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-2EA44F?style=for-the-badge)

Moteur d'intelligence artificielle pour la détection d'anomalies vitales (chutes, arrêts cardiaques, détresse) à partir de données de bracelets connectés.

> ✅ Bracelet autonome : **pré‑configuré** et **sans application ni bouton** en usage normal.

---

## 🧪 Aperçu

> *(Ajoute une capture d’écran ou un GIF)*

![Aperçu](./screenshots/app-preview.png)

---

## ✅ Objectifs V1

- Détection **chute**
- Détection **anomalies cardiaques** (brady/tachycardie, HRV anormale)
- Détection **immobilité prolongée**
- Contraintes **embarqué** (modèles légers, export TFLite/ONNX)

---

## 🧬 Data Schema (format canonique : Parquet)

Chaque ligne représente **un échantillon horodaté**.

### Colonnes obligatoires

| Colonne | Type | Unité | Description |
|---|---|---|---|
| `timestamp` | int64 | ms (epoch) | Horodatage échantillon |
| `device_id` | string | — | Identifiant bracelet |
| `accel_x` | float32 | g | Accélération axe X |
| `accel_y` | float32 | g | Accélération axe Y |
| `accel_z` | float32 | g | Accélération axe Z |
| `gyro_x` | float32 | deg/s | Gyroscope axe X |
| `gyro_y` | float32 | deg/s | Gyroscope axe Y |
| `gyro_z` | float32 | deg/s | Gyroscope axe Z |
| `heart_rate_bpm` | float32 | bpm | Fréquence cardiaque |
| `skin_temp_c` | float32 | °C | Température cutanée |
| `battery_pct` | float32 | % | Batterie |

### Colonnes optionnelles

| Colonne | Type | Unité | Description |
|---|---|---|---|
| `spo2_pct` | float32 | % | Saturation oxygène |
| `gps_lat` | float64 | deg | Latitude |
| `gps_lon` | float64 | deg | Longitude |
| `hrv_ms` | float32 | ms | HRV (si calculé) |

### Labels (si dataset supervisé)

| Colonne | Type | Valeurs |
|---|---|---|
| `label_fall` | int8 | 0/1 |
| `label_immobile` | int8 | 0/1 |
| `label_cardiac` | int8 | 0/1 |

### Fréquences recommandées

- Accéléromètre/Gyro : **50–100 Hz**
- Fréquence cardiaque/Température/SpO2 : **1–25 Hz**
- GPS : **à l’alerte** ou toutes les 5 min

---

## ✨ Fonctionnalités existantes (actuelles)

- Génération de données synthétiques (`src/data/generator.py`)
- Extraction de features basiques (`src/features/extract.py`)
- Détection d’anomalies simple (Isolation Forest)
- Structure de projet standard ML + tests smoke

---

## 🧱 Structure du projet

```
viral-signs-ai/
├── data/                 # Données brutes, traitées et synthétiques
│   ├── raw/
│   ├── processed/
│   └── synthetic/
├── notebooks/            # Explorations et prototypes
├── src/                  # Code source principal
│   ├── api/              # API (placeholder)
│   ├── data/             # Génération et prétraitement
│   ├── features/         # Extraction de caractéristiques
│   └── models/           # Modèles ML (entraînement, prédiction)
├── tests/                # Tests unitaires
├── models_saved/         # Modèles entraînés
└── config/               # Fichiers de configuration
```

---

## 🛠️ Prérequis

- Python 3.11+
- pip

---

## 🚀 Stack Technique

- Python
- Pandas
- scikit-learn
- NumPy

---

## 🧪 Entraînement (pipeline)

Exemple (Parquet) :

```bash
python scripts/train_pipeline.py --data data/processed --output models_saved
```

---

## 🔮 Roadmap

- [x] Structure du projet
- [ ] Schéma de données + pipeline ingestion
- [ ] Détection chute (edge)
- [ ] Détection anomalies cardiaques (edge)
- [ ] Détection immobilité (edge)
- [ ] Export modèles TFLite/ONNX

---

## 📄 Licence

Licence **MIT**.
