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

## ✨ Fonctionnalités existantes (actuelles)

- Génération de données synthétiques (`src/data/generator.py`)
- Extraction de features basiques (`src/features/extract.py`)
- Détection d’anomalies simple (Isolation Forest)
- Structure de projet standard ML + tests smoke

---

## ✅ Fonctionnalités nécessaires (prioritaires)

- Génération de données plus réalistes (bruit, dérives, événements)
- Feature engineering avancé (HRV, fenêtres glissantes, stats robustes)
- Pipeline d’entraînement/évaluation reproductible
- Sauvegarde/chargement de modèles

---

## ✨ Fonctionnalités valeur ajoutée

- Détection multi‑événements (chute, immobilité, arythmie)
- API temps réel (FastAPI)
- Dashboard de monitoring
- Optimisation embarquée (TensorFlow Lite / ONNX)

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

## 🛠️ Lancement

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

---

## ⚙️ Configuration

Fichier: `config/default.yaml`

Exemple:

```
project:
  name: viral-signs-ai
  seed: 42

data:
  sample_rate_hz: 50
  window_seconds: 5
```

---

## 📊 Utilisation rapide

```python
from src.data.generator import generate_heart_rate_data
from src.models.anomaly_detector import AnomalyDetector

df = generate_heart_rate_data(n_samples=1000)

detector = AnomalyDetector()
detector.train(df)

anomalies = detector.predict(df)
```

---

## 🚀 Stack Technique

- Python
- Pandas
- scikit-learn
- NumPy

---

## 🔮 Roadmap

- [x] Structure du projet
- [ ] Génération de données synthétiques réalistes
- [ ] Extraction de features (HRV, accélération, etc.)
- [ ] Modèle de détection de chute (seuils + ML)
- [ ] Modèle de détection d'anomalies cardiaques
- [ ] API REST légère
- [ ] Tests avec premiers bracelets BLE
- [ ] Optimisation embarquée (TensorFlow Lite)

---

## 🤝 Contribution

Projet en construction. Toute idée ou PR est bienvenue !

---

## 📄 Licence

Licence **MIT**.
