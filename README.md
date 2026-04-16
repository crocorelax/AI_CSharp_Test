# IA Image Lab (TorchSharp / WPF)

IA Image Lab est un outil desktop en C# pour entraîner et tester des modèles de classification d’images directement avec TorchSharp, sans Python. L’objectif est de gérer tout le pipeline ML dans une seule application : dataset → entraînement → inférence.

L’utilisateur charge un dossier d’images organisé par classes, puis sélectionne un modèle (ResNet18, MobileNetV2…). Les paramètres du modèle sont générés dynamiquement dans l’interface, ce qui permet de modifier l’architecture sans toucher au code UI.

L’entraînement s’effectue en boucle classique (batchs, forward, loss, backprop), avec suivi en temps réel et évaluation automatique à chaque epoch. Un checkpoint est généré à la fin pour sauvegarder poids + config + labels.

L’inférence permet ensuite de charger une image et obtenir une prédiction instantanée avec le même preprocessing que l’entraînement.

Architecture :

* DatasetLoader 📁
* ModelRegistry 🧠
* IATrainer ⚙️
* ModelService 🔍

Technos : TorchSharp + WPF + ONNX (inférence)

Points clés :

* modèles configurables via UI
* pipeline entraînement complet en local
* architecture modulaire extensible 🚀

Limitations :

* export ONNX incomplet dû à TorchSharp
