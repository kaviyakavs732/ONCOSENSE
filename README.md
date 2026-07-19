# 🎀 OncoSense — Breast Cancer Detection System

> AI-powered early detection using CNN mammogram analysis + Random Forest clinical data classification.

---

## 📁 Project Structure

```
oncosense/
├── frontend/                   ← HTML/CSS/JS Web App
│   ├── index.html              ← Main multi-tab application
│   ├── css/style.css           ← Rose & lavender awareness theme
│   └── js/app.js               ← Navigation, upload, result rendering
│
├── ml_model/                   ← Python ML API (Flask)
│   ├── app.py                  ← Flask server + RF + CNN models
│   ├── requirements.txt        ← Python dependencies
│   └── models/                 ← Saved model files (auto-generated)
│
├── backend/                    ← Java Spring Boot Gateway
│   ├── pom.xml                 ← Maven build config
│   └── src/main/java/com/oncosense/
│       ├── OncoSenseApplication.java
│       ├── controller/PredictionController.java
│       ├── service/PredictionService.java
│       └── model/PredictionResponse.java
│
└── README.md
```

---

## 🚀 Quick Start (Frontend Only)

The simplest way to run OncoSense **without any backend**:

1. Open `frontend/index.html` in any modern browser.
2. That's it! The frontend runs a simulated ML engine in JavaScript.

> ⚠️ The JS simulation demonstrates the full UI flow. For real predictions, connect the Java + Python backends.

---

## 🐍 Step 1 — Set Up Python ML API

### Prerequisites
- Python 3.9 or higher
- pip

### Install & Run

```bash
cd ml_model

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Linux/macOS
# venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt

# Start the API server
python app.py
```

The ML API will be available at: **http://localhost:5000**

### API Endpoints

| Method | Endpoint        | Description                       |
|--------|-----------------|-----------------------------------|
| GET    | /api/health     | Check server + model status       |
| POST   | /api/predict    | Run breast cancer prediction      |
| POST   | /api/train      | Retrain models (admin)            |

### Testing the API

```bash
# Health check
curl http://localhost:5000/api/health

# Prediction with patient data only
curl -X POST http://localhost:5000/api/predict \
  -F 'patientData={"radius_mean":18.5,"texture_mean":24.2,"area_mean":950}'

# Prediction with image
curl -X POST http://localhost:5000/api/predict \
  -F 'image=@/path/to/mammogram.jpg' \
  -F 'patientData={"radius_mean":18.5}'
```

---

## ☕ Step 2 — Set Up Java Backend

### Prerequisites
- Java 17 or higher
- Maven 3.8+

### Build & Run

```bash
cd backend

# Build
mvn clean package -DskipTests

# Run
java -jar target/oncosense-backend-1.0.0.jar
```

The Java gateway will be at: **http://localhost:8080**

### Verify

```bash
curl http://localhost:8080/api/health
```

---

## 🌐 Step 3 — Connect Frontend to Backend

In `frontend/js/app.js`, replace the `simulateMlPrediction()` call inside `runAnalysis()` with a real fetch:

```javascript
// Replace the setTimeout block with:
const formData = new FormData();
if (uploadedImage) formData.append('image', uploadedImage);
formData.append('patientData', JSON.stringify({
  radius_mean:     parseFloat(document.getElementById('radius').value)      || undefined,
  texture_mean:    parseFloat(document.getElementById('texture').value)     || undefined,
  area_mean:       parseFloat(document.getElementById('area').value)        || undefined,
  smoothness_mean: parseFloat(document.getElementById('smoothness').value)  || undefined,
}));

const response = await fetch('http://localhost:8080/api/predict', {
  method: 'POST',
  body: formData
});
const data = await response.json();
if (data.success) {
  renderResults({
    isMalignant:    data.isMalignant,
    classification: data.classification,
    confidence:     data.confidence,
    stage:          data.stage,
    location:       data.tumorLocation,
    cnnNote:        data.cnnFinding,
    birads:         data.biRads,
    patientName:    document.getElementById('patientName').value || 'Patient',
    timestamp:      new Date().toLocaleString()
  });
}
```

---

## 🤖 ML Models

### Random Forest (Structured Data)
- **Dataset**: Breast Cancer Wisconsin Diagnostic (Kaggle / sklearn)
- **Features**: 30 numeric features (radius, texture, perimeter, area, etc.)
- **Accuracy**: ~97–98% on test split
- **Auto-trains** on first launch if no saved model found

### CNN (Mammogram Image Analysis)
- **Architecture**: 4-layer Conv2D with BatchNorm, GlobalAvgPooling, Dropout
- **Input size**: 128×128 RGB
- **Training note**: Demo uses synthetic data. For production:
  - Download [CBIS-DDSM](https://wiki.cancerimagingarchive.net/display/Public/CBIS-DDSM) or [VinDr-Mammo](https://vindr.ai/datasets/mammo) dataset
  - Place images in `ml_model/data/` with labels
  - Update `train_cnn()` to load real data

### Ensemble
- Final score = 0.45 × RF + 0.55 × CNN
- CNN weight is higher since mammogram imaging is the gold standard

---

## 📊 Application Features

| Feature | Description |
|---------|-------------|
| 🏠 Home | Animated hero with statistics & CTA |
| 🧬 About Cancer | Types, symptoms, risk factors, staging |
| 🩺 Awareness | Self-exam guide, mammogram scheduling |
| 💬 Survivor Stories | 4 patient stories with empathy-first design |
| 🥗 Health Tips | Nutrition, exercise, sleep, screening calendar |
| 🔬 Detection Module | Image upload + clinical form + AI results |

---

## 🎨 Design System

- **Theme**: Soft rose `#e84c78` + lavender `#9b6fd4`
- **Fonts**: Cormorant Garamond (display) + DM Sans (body)
- **Motif**: 🎀 Pink ribbon breast cancer awareness
- **Layout**: Fixed navbar + full-height slide transitions

---

## ⚠️ Disclaimer

OncoSense is an academic/educational project demonstrating AI integration in healthcare.
**Results must be confirmed by a certified radiologist and oncologist before any clinical decision.**
This tool is not FDA-approved and must not replace professional medical advice.

---

## 📚 References

- [Wisconsin Breast Cancer Dataset — UCI/Kaggle](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data)
- [CBIS-DDSM Mammography Dataset](https://wiki.cancerimagingarchive.net/display/Public/CBIS-DDSM)
- [American Cancer Society — Breast Cancer Facts](https://www.cancer.org/cancer/breast-cancer.html)
- [WHO — Breast Cancer](https://www.who.int/news-room/fact-sheets/detail/breast-cancer)

---

*Built with Python (Flask + sklearn + Keras) · Java (Spring Boot) · HTML/CSS/JS*
