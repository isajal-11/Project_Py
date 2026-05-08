# 🌬️ Vaayu — Air Quality Intelligence Dashboard

> **Vaayu** (वायु) — Sanskrit for *wind* or *air* — is a Python-based air quality monitoring and analytics platform that tracks, analyzes, and visualizes pollution data for Indian cities.

---

## 📸 Overview

Vaayu fetches real-time and historical Air Quality Index (AQI) data, stores it locally, and presents it through an interactive dashboard — helping users understand pollution trends and make informed decisions about their health and environment.

---

## 🗂️ Project Structure

```
Pollution_Data/
├── assets/                  # Static assets (icons, images)
├── core/
│   ├── __init__.py
│   ├── analytics.py         # AQI analysis and trend computation
│   ├── database.py          # Database read/write operations
│   └── fetcher.py           # Data fetching from APIs / sources
├── data/
│   ├── AQI_daily_2025_Delhi.csv   # Historical AQI dataset for Delhi
│   ├── diary.json           # Logged entries / notes
│   └── telemetry.db         # Local SQLite database
├── gui/
│   ├── __init__.py
│   └── dashboard.py         # GUI dashboard (charts & UI)
├── app.py                   # Application entry point
└── main.py                  # Main runner / CLI entry
```

---

## ⚙️ Features

- 📊 **AQI Analytics** — Daily, weekly, and monthly trend analysis
- 🗄️ **Local Database** — SQLite-based storage for offline access
- 🌐 **Data Fetching** — Pulls pollution data from external sources
- 🖥️ **Interactive Dashboard** — Visual GUI for exploring AQI metrics
- 📁 **CSV Support** — Import and analyze historical AQI datasets
- 🏙️ **City Focus** — Currently tracking Delhi (2025 data included)

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/isajal-11/Project_Py.git
cd Project_Py

# Install dependencies
pip install -r requirements.txt
```

### Run the App

```bash
python app.py
```

Or via the main runner:

```bash
python main.py
```

---

## 📦 Dependencies

> Add your actual dependencies to `requirements.txt`. Common ones for this stack:

```
pandas
matplotlib
requests
sqlite3
tkinter
```

---

## 📊 Data Sources

- `AQI_daily_2025_Delhi.csv` — Daily AQI readings for Delhi (2025)
- Live data fetched via `core/fetcher.py`

---

## 🛣️ Roadmap

- [ ] Add support for more Indian cities
- [ ] Real-time AQI alerts / notifications
- [ ] Web-based dashboard (Flask / Streamlit)
- [ ] AQI forecasting using ML models
- [ ] Export reports as PDF

---

## 🤝 Contributing

Pull requests are welcome! For major changes, please open an issue first to discuss what you'd like to change.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

## 👤 Author

**isajal-11**
- GitHub: [@isajal-11](https://github.com/isajal-11)

---

> *"Breathe better. Know your air."* 🌿
