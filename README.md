🌱 Soil AI — AgriTech Project

Description :
Soil AI est une application basée sur l’Intelligence Artificielle permettant d’identifier automatiquement le type de sol à partir d’une image et de recommander des cultures adaptées au contexte agricole sénégalais.


Fonctionnalités:
- Classification du type de sol à partir d’une image
- Classification du type de sol à partir d’une image
- Recommandation de cultures basée sur les données FAO
- Intégration des données météo locales
- Score dynamique pour chaque culture recommandée
- Explication visuelle du modèle (Grad-CAM)
- Notification automatique via Telegram

Types de sols détectés :
Alluvial Soil
Arid Soil
Black Soil
Laterite Soil
Mountain Soil
Red Soil
Yellow Soil

Installation:
1. cloner le repository
git clone https://github.com/Silamakha/Agritech.git

2. Créer un environnement virtuel
python -m venv venv

Activation:
venv\Scripts\activate    sous windows
venv\Scripts\activate    sous Linux / Mac

3. Installer les dépendances
pip install -r requirements.txt

4. Créer un fichier .env
Créer un fichier .env :
WEATHER_API_KEY=your_api_key
TELEGRAM_TOKEN=your_token
TELEGRAM_CHAT_ID=your_chat_id

5. Lancer l’application
python app.py