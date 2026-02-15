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

# Générer des données synthétiques
df = generate_heart_rate_data(n_samples=1000)

# Entraîner un détecteur
detector = AnomalyDetector()
detector.train(df)

# Prédire
anomalies = detector.predict(df)
```

---

## 📈 Roadmap

- [x] Structure du projet
- [ ] Génération de données synthétiques réalistes
- [ ] Extraction de features (HRV, accélération, etc.)
- [ ] Modèle de détection de chute (seuils + ML)
- [ ] Modèle de détection d'anomalies cardiaques
- [ ] API REST légère
- [ ] Tests avec premiers bracelets BLE
- [ ] Optimisation pour embarqué (TensorFlow Lite)

---

## 🤝 Contribution

Projet en cours de construction. Toute idée ou PR est bienvenue !

---

## 📝 Licence

MIT
```

Ce README est maintenant parfaitement aligné et structuré ! Bon courage pour ton projet 💪
