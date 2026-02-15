```markdown
# WIN ML 🫀

Moteur d'intelligence artificielle pour la détection d'anomalies vitales (chutes, arrêts cardiaques, détresse) à partir de données de bracelets connectés.

> 🚧 **Phase actuelle** : Développement du noyau ML sur données synthétiques avant intégration hardware.

---

## 🎯 Objectif

Ce projet vise à créer un modèle capable de détecter en temps réel des situations critiques à partir de signaux biométriques (rythme cardiaque, accélération, etc.), sans nécessiter d'action manuelle de l'utilisateur.

---

## 🧠 Problématique

Détecter des patterns comme :
- Chute brutale
- Immobilité prolongée après un choc
- Anomalie cardiaque soudaine
- Variation anormale des signes vitaux

---

## 🏗️ Architecture du projet

```
win-ml/
│
├── data/                       # Données brutes, traitées et synthétiques
│   ├── raw/
│   ├── processed/
│   └── synthetic/
│
├── notebooks/                   # Explorations et prototypes
│
├── src/                         # Code source principal
│   ├── data/                    # Génération et prétraitement
│   ├── features/                 # Extraction de caractéristiques
│   ├── models/                   # Modèles ML (entraînement, prédiction)
│   └── api/                      # Future API
│
├── tests/                        # Tests unitaires
├── models_saved/                 # Modèles entraînés
└── config/                       # Fichiers de configuration
```

---

## 🧪 Phase 1 : Simulation & Preuve de concept

En attendant l'intégration hardware, nous travaillons avec :

- **Données synthétiques** générées via `src/data/generator.py`
- **Simulation** de signaux de bracelets (rythme cardiaque, accéléromètre)
- **Modèles** : Détection d'anomalies (Isolation Forest, Autoencoders, LSTM)

---

## 🚀 Installation

```bash
# Cloner le repo
git clone https://github.com/ton-org/win-ml.git
cd win-ml

# Créer un environnement virtuel
python -m venv venv
source venv/bin/activate  # sous Windows: venv\Scripts\activate

# Installer les dépendances
pip install -r requirements.txt
```

---

## 📊 Utilisation rapide

```python
from src.data.generator import generate_heart_rate_data
from src.models.anomaly_detector import AnomalyDetector
# Vital Signs AI 🫀

Moteur d'intelligence artificielle pour la détection d'anomalies vitales (chutes, arrêts cardiaques, détresse) à partir de données de bracelets connectés.

> 🚧 **Phase actuelle** : noyau ML sur données synthétiques, avant intégration hardware.

## 🎯 Objectif

Créer un modèle capable de détecter en temps réel des situations critiques à partir de signaux biométriques (rythme cardiaque, accélération, etc.), sans action manuelle de l'utilisateur.

## 🧠 Problématique

Détecter des patterns tels que :

- Chute brutale
- Immobilité prolongée après un choc
- Anomalie cardiaque soudaine
- Variation anormale des signes vitaux

## 🏗️ Structure du projet

```
vital-signs-ai/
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

## 🧪 Phase 1 : Simulation & preuve de concept

En attendant l'intégration hardware :

- Données synthétiques via `src/data/generator.py`
- Simulation de signaux (rythme cardiaque, accéléromètre)
- Modèles : détection d'anomalies (Isolation Forest, Autoencoders, LSTM)

## 🚀 Installation

```bash
git clone https://github.com/ton-org/vital-signs-ai.git
cd vital-signs-ai

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

## 📊 Utilisation rapide

```python
from src.data.generator import generate_heart_rate_data
from src.models.anomaly_detector import AnomalyDetector

df = generate_heart_rate_data(n_samples=1000)

detector = AnomalyDetector()
detector.train(df)

anomalies = detector.predict(df)
```

## 📈 Roadmap

- [x] Structure du projet
- [ ] Génération de données synthétiques réalistes
- [ ] Extraction de features (HRV, accélération, etc.)
- [ ] Modèle de détection de chute (seuils + ML)
- [ ] Modèle de détection d'anomalies cardiaques
- [ ] API REST légère
- [ ] Tests avec premiers bracelets BLE
- [ ] Optimisation embarquée (TensorFlow Lite)

## 🤝 Contribution

Projet en construction. Toute idée ou PR est bienvenue !

## 📝 Licence

MIT
