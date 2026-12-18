# ⚡ WattWise — Smart Energy Anomaly Detection & Bill Optimizer

A hardware-agnostic, Data Science-driven web application that detects abnormal electrical load spikes, overnight HVAC waste, and Time-of-Day (ToD) tariff overruns for Indian educational campuses and SMEs — translating every kilowatt anomaly directly into estimated **Indian Rupee (₹)** losses and **Scope 2 CO₂** emissions.

Built as a **B.Tech VII-th Semester (2026–27) Startup & Entrepreneurial Activity (BCS-754)** prototype at **Babu Banarasi Das Institute of Technology & Management (BBDITM), Lucknow** (affiliated to **Dr. A.P.J. Abdul Kalam Technical University, Uttar Pradesh**).

---

## ✨ Key Features

- **Zero-Hardware CSV Onboarding:** Runs out-of-the-box on a realistic 30-day simulated Indian campus smart-meter dataset (`720` hourly readings with injected faults and transient sensor dropouts) or accepts any custom uploaded CSV (`timestamp_ist`, `actual_kw`).
- **Automated Gap Imputation & Feature Engineering:** Aligns IST timestamps, linearly interpolates short sensor dropouts (up to 3 hours), and computes cyclical time encodings (`sin`/`cos` of hour/24).
- **Calendar-Aware Baseline + Isolation Forest:** Pairs a harmonic Ridge load baseline regressor with an unsupervised `IsolationForest` scorer (`n_estimators=200`, `contamination=0.04`) to catch subtle overnight HVAC leaks (~36 kW) without triggering false alarms during normal midday lecture peaks (~70 kW).
- **UPERC Time-of-Day (ToD) Tariff Engine:** Interactive controls for base energy rate (₹/kWh), 17:00–22:00 peak surcharge (%), sanctioned demand limit (kVA), and CEA grid emission factor (kg CO₂/kWh).
- **WhatsApp Alert Preview:** Simulates instant, rupee-quantified alerts designed for non-technical estate officers and SME owners.
- **ROI & SaaS Payback Calculator:** Interactive monthly cost composition chart and payback estimator across WattWise's Starter (`₹1,999/mo`), Growth (`₹3,999/mo`), and Campus Pro (`₹7,999/mo`) plans.
- **Model Validation & Export:** Displays live Precision, Recall, F1-Score, and TP/FP/FN counts on labeled benchmark data, with one-click CSV export for both the anomaly report and sample dataset.

---

## 🛠️ Tech Stack

| Layer | Tools / Libraries |
| :--- | :--- |
| **Frontend & Dashboard** | Streamlit, Custom Dark UI CSS |
| **Data Processing** | Python 3.10+, Pandas, NumPy |
| **Machine Learning** | Scikit-learn (`Ridge` harmonic baseline, `IsolationForest`) |
| **Visualization** | Plotly |
| **Domain / Tariff Logic** | UPERC slab & Time-of-Day (17:00–22:00) peak surcharge engine, CEA CO₂ factor (`0.71 kg CO₂/kWh`) |

---

## 📁 Project Structure

```text
WattWise/
├── wattwise_app.py           # Complete Streamlit web app & ML anomaly pipeline
├── campus_load_30days.csv    # 30-day simulated Indian campus smart-meter dataset (720 rows)
├── requirements.txt          # Python package dependencies
└── README.md                 # Project documentation & setup guide
```

---

## 🚀 Getting Started (Run Locally)

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/WattWise.git
cd WattWise
```

### 2. Create and activate a virtual environment
**Windows (Command Prompt):**
```bash
python -m venv venv
venv\Scripts\activate
```

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Launch the dashboard
```bash
streamlit run wattwise_app.py
```

The app will open automatically in your browser at `http://localhost:8501`.

---

## 📊 Dashboard Tabs Overview

1. **Live Load & Anomalies:** Toggle between a 24-hour zoom (highlighting the shaded 17:00–22:00 UPERC peak tariff window) and the full 30-day overview with interactive red anomaly markers.
2. **Alert Log & WhatsApp Preview:** Filter flagged events by severity (`Critical`, `High`, `Warning`) and inspect a live WhatsApp-style alert showing hourly and 6-hour projected rupee loss.
3. **UPERC Tariff & ROI Optimizer:** View monthly cost breakdown (Base Energy vs. Peak Surcharge vs. Avoidable Waste) and estimate payback period across subscription tiers.
4. **Model Validation & Export:** Inspect live Precision/Recall/F1 metrics on the labeled benchmark dataset and download `wattwise_anomaly_report.csv` or `campus_load_30days.csv`.

---

## 📄 Custom CSV Format

To test your own smart-meter export via the sidebar uploader, provide a CSV with at least these two columns:

| Column | Required | Description |
| :--- | :---: | :--- |
| `timestamp_ist` | Yes | Timestamp in IST (e.g., `2026-11-01 14:00:00`) |
| `actual_kw` | Yes | Active electrical load in kW |
| `power_factor` | No | Power factor (defaults to `0.92` if omitted) |
| `apparent_kva` | No | Apparent demand in kVA (auto-computed if omitted) |
| `true_fault` | No | Optional binary label (`0`/`1`) to compute Precision/Recall/F1 |

---

## 🌍 UN Sustainable Development Goals (SDGs)

- **SDG 7 (Affordable and Clean Energy):** Improves building energy efficiency by cutting avoidable overnight and peak-hour electricity waste.
- **SDG 9 (Industry, Innovation and Infrastructure):** Brings affordable ML-based analytics to underserved Tier-2/3 campuses and SMEs.
- **SDG 12 (Responsible Consumption and Production):** Promotes responsible energy use and early equipment fault detection.
- **SDG 13 (Climate Action):** Tracks indirect Scope 2 CO₂ emissions avoided using India's CEA grid emission factor.

---

## 👥 Team & Academic Details

- **Ashish Kumar Mishra** (`2300541540015`)
- **Kotish Trivedi** (`2300541540027`)
- **Supervisor:** Mr. Shashank Yadav, Assistant Professor, CSE (Data Science) Department
- **Institution:** Babu Banarasi Das Institute of Technology & Management (BBDITM), Lucknow
- **University:** Dr. A.P.J. Abdul Kalam Technical University (AKTU), Uttar Pradesh
- **Course:** BCS-754 — Startup and Entrepreneurial Activity (7th Semester, 2026–27)

---

## 🔮 Future Scope

- 90-day live campus pilot using real utility smart-meter feeds.
- Prophet multi-season forecasting integration and TimescaleDB time-series storage.
- Non-Intrusive Load Monitoring (NILM) appliance disaggregation from a single main meter.
- Rooftop solar PV + battery storage optimization and automated IoT relay controls.
