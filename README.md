```markdown
# WIN ML 🫀

Moteur d'intelligence artificielle pour la détection d'anomalies vitales (chutes, arrêts cardiaques, détresse) à partir de données de bracelets connectés.

> 🚧 **Phase actuelle** : Développement du noyau ML sur données synthétiques avant intégration hardware.

---

## 🎯 Objectif

Ce projet vise à créer un modèle capable de détecter en temps réel des situations critiques à partir de signaux biométriques (rythme cardiaque, accélération, etc.), sans nécessiter d'action manuelle de l'utilisateur.

# 🫀 Viral Signs AI (viral-signs-ai)

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.x-150458?style=for-the-badge&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.26%2B-013243?style=for-the-badge&logo=numpy&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-2EA44F?style=for-the-badge)

Bracelet autonome de détection d’anomalies vitales (chute, malaise, arrêt cardiaque) **sans application ni bouton** en usage normal.

## ✅ Fait (réel et opérationnel)

- Schéma de données canonique (Parquet)
- Ingestion + validation du schéma
- Fenêtrage temporel + extraction de features
- Entraînement baseline (chute/immobilité/cardiaque)
- Dataset builder (synthétique) + conversion CSV → Parquet
- Tests unitaires passants

## 🛠️ À faire (prochaines étapes produit)

- Pipeline d’évaluation train/val (F1, recall, confusion matrix)
- Export **edge** (ONNX/TFLite) + quantization
- Script d’inférence temps réel (streaming windows)
- Monitoring des faux positifs / faux négatifs

## 🚀 Améliorations futures

- Modèles séquentiels (LSTM/CNN 1D) pour chutes avancées
- Personnalisation par utilisateur (profil normal)
- Auto‑calibration capteurs + dérive batterie
- Détection multi‑événements et règles d’alerte adaptatives

---

## 🧬 Data Schema (format canonique : Parquet)

Chaque ligne = **un échantillon horodaté**.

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

---

## 🧪 Dataset builder

```bash
python scripts/build_dataset.py --output data/synthetic --devices 5 --minutes 10 --sample-rate 50
```

```bash
python scripts/convert_to_parquet.py --input data/raw --output data/processed
```

```bash
python scripts/validate_dataset.py --data data/processed
```

---

## 🧪 Entraînement (pipeline)

```bash
python scripts/train_pipeline.py --data data/processed --output models_saved
```

---

## 📄 Licence

Licence **MIT**.

## 📄 Licence

Licence **MIT**.
```
