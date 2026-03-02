from flask import Flask, request, render_template
from PIL import Image
import os
import requests
import cv2
import numpy as np
import json
from datetime import datetime
from dotenv import load_dotenv
from model import load_model, predict_image, generate_gradcam, CLASSES

# Charger variables d'environnement
load_dotenv()

app = Flask(__name__)

MODEL = load_model("efficientnet_soil_1.pth")

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ==============================
# FAO JSON
# ==============================
with open("fao_soil_crop_mapping.json", "r", encoding="utf-8") as f:
    FAO_DATA = json.load(f)

# ==============================
# CONFIG API WEATHER
# ==============================
API_KEY = os.getenv("OPENWEATHER_API_KEY")

# ==============================
# TELEGRAM CONFIG
# ==============================
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

def send_telegram_message(message):
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
        data = {
            "chat_id": TELEGRAM_CHAT_ID,
            "text": message,
            "parse_mode": "Markdown"
        }
        requests.post(url, data=data)
    except Exception as e:
        print("Telegram message error:", e)

def send_telegram_photo(photo_path, caption=""):
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto"
        with open(photo_path, "rb") as photo:
            requests.post(
                url,
                data={"chat_id": TELEGRAM_CHAT_ID, "caption": caption},
                files={"photo": photo}
            )
    except Exception as e:
        print("Telegram photo error:", e)

# ==============================
# GPS → VILLE
# ==============================
def get_city_from_coords(lat, lon):
    try:
        url = f"http://api.openweathermap.org/geo/1.0/reverse?lat={lat}&lon={lon}&limit=1&appid={API_KEY}"
        r = requests.get(url).json()
        return r[0]["name"]
    except:
        return "Dakar"

# ==============================
# METEO ACTUELLE
# ==============================
def get_weather(city):
    try:
        url = f"https://api.openweathermap.org/data/2.5/weather?q={city},SN&appid={API_KEY}&units=metric"
        data = requests.get(url).json()
        return {
            "temperature": data["main"]["temp"],
            "humidity": data["main"]["humidity"],
            "description": data["weather"][0]["description"]
        }
    except:
        return {"temperature": 30, "humidity": 60, "description": "Indisponible"}

# ==============================
# PREVISION (moyenne forecast)
# ==============================
def get_30day_forecast(city):
    try:
        url = f"https://api.openweathermap.org/data/2.5/forecast?q={city},SN&appid={API_KEY}&units=metric"
        data = requests.get(url).json()
        temps = [item["main"]["temp"] for item in data["list"]]
        return round(sum(temps) / len(temps), 1)
    except:
        return 30

# ==============================
# SAISON SENEGAL
# ==============================
def get_season():
    month = datetime.now().month
    if 6 <= month <= 10:
        return "Hivernage 🌧"
    return "Saison sèche ☀"

# ==============================
# SCORE INTELLIGENT
# ==============================
def compute_crop_score(crop_name, weather, season, forecast_temp):

    score = 50
    temp = weather["temperature"]
    humidity = weather["humidity"]

    if 22 <= temp <= 33:
        score += 15

    if 45 <= humidity <= 85:
        score += 15

    if 22 <= forecast_temp <= 34:
        score += 10

    rainy_crops = ["Riz", "Maïs"]
    dry_crops = ["Mil", "Sorgho", "Arachide"]

    if "Hivernage" in season and crop_name in rainy_crops:
        score += 10

    if "Saison sèche" in season and crop_name in dry_crops:
        score += 10

    return min(score, 100)

# ==============================
# COULEUR SOL
# ==============================
def get_soil_color(soil_type):
    colors = {
        "Red_Soil": "#c0392b",
        "Yellow_Soil": "#f1c40f",
        "Alluvial_Soil": "#27ae60",
        "Black_Soil": "#2c3e50",
        "Laterite_Soil": "#d35400",
        "Mountain_Soil": "#7f8c8d",
        "Arid_Soil": "#e67e22",
    }
    return colors.get(soil_type, "#2e7d32")

# ==============================
# ROUTE PRINCIPALE
# ==============================
@app.route("/", methods=["GET", "POST"])
def index():

    if request.method == "POST":

        lat = request.form.get("lat")
        lon = request.form.get("lon")

        city = get_city_from_coords(lat, lon) if lat and lon else "Dakar"

        file = request.files["image"]
        img = Image.open(file.stream).convert("RGB")

        pred, conf, tensor = predict_image(MODEL, img)

        image_path = os.path.join(UPLOAD_FOLDER, "input.jpg")
        img.save(image_path)

        cam = generate_gradcam(MODEL, tensor, CLASSES.index(pred))
        img_np = np.array(img)
        cam_resized = cv2.resize(cam, (img_np.shape[1], img_np.shape[0]))
        heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
        img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        overlay = cv2.addWeighted(img_bgr, 0.6, heatmap, 0.4, 0)

        gradcam_path = os.path.join(UPLOAD_FOLDER, "gradcam.jpg")
        cv2.imwrite(gradcam_path, overlay)

        soil_info = FAO_DATA.get(pred, {})
        crops = soil_info.get("suitable_crops", [])

        weather = get_weather(city)
        forecast_temp = get_30day_forecast(city)
        season = get_season()

        crops_with_score = []
        for crop in crops:
            score = compute_crop_score(crop, weather, season, forecast_temp)
            crops_with_score.append({"name": crop, "score": score})

        soil_color = get_soil_color(pred)

        # ==============================
        # TELEGRAM ALERT
        # ==============================
        if crops_with_score:
            top_crop = max(crops_with_score, key=lambda x: x["score"])
            telegram_message = f"""
🌍 *Nouvelle Analyse Soil AI*

🧱 Sol : {pred.replace("_"," ")}
📍 Région : {city}
🌡 Température : {weather['temperature']}°C
💧 Humidité : {weather['humidity']}%
🌦 Saison : {season}

🌾 Meilleure culture :
{top_crop['name']} ({top_crop['score']}%)
"""
            send_telegram_message(telegram_message)
            send_telegram_photo(gradcam_path, "Analyse GradCAM Soil AI")

        return render_template(
            "soils/alluvial.html",
            prediction=pred,
            confidence=f"{conf*100:.2f}",
            crops=crops_with_score,
            correspondance=soil_info.get("correspondance_senegalaise"),
            soil_description=soil_info.get("description"),
            water_need=soil_info.get("water_requirement"),
            sources=soil_info.get("sources", []),
            gradcam_path=gradcam_path,
            weather=weather,
            forecast_temp=forecast_temp,
            season=season,
            soil_color=soil_color,
            region=city
        )

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)