# Titanic Survival Prediction 🚢

A professional, production-ready web application that predicts passenger survival on the Titanic using machine learning. Built with Python, Flask, and scikit-learn, this project demonstrates end-to-end data science workflow, from data preprocessing to model deployment.

---

## 🌟 Features

- User-friendly web interface for predictions
- Pre-trained ML model (Random Forest)
- Scalable and modular codebase
- Clean, modern UI with custom CSS
- Ready for deployment on any platform

---

## 📸 Screenshots

| Home Page                              | Prediction Result                        |
|----------------------------------------|------------------------------------------|
| ![Home Screenshot](screenshots/home.png) | ![Result Screenshot](screenshots/result.png) |

---

## 🛠️ Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/titanic-machinelearning.git
   cd titanic-machinelearning
   ```
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Run the app:**
   ```bash
   python app.py
   ```
4. **Open in browser:**
   Visit `http://127.0.0.1:5000/`

---

## 📂 Project Structure

```
├── app.py                # Main Flask app
├── requirements.txt      # Python dependencies
├── scaler.pkl            # Pre-fitted scaler for preprocessing
├── titanic_model.pkl     # Trained ML model
├── train.csv             # Training dataset
├── static/
│   └── style.css         # Custom styles
└── templates/
    └── index.html        # Main HTML template
```

---

## 🤖 Model Details

- **Algorithm:** Random Forest Classifier
- **Features Used:** Pclass, Sex, Age, SibSp, Parch, Fare, Embarked
- **Preprocessing:** StandardScaler
- **Training Data:** [Kaggle Titanic Dataset](https://www.kaggle.com/c/titanic/data)

---

## 🤝 Contributing

Pull requests are welcome! For major changes, please open an issue first to discuss what you would like to change.

---

## 📄 License

[MIT](LICENSE)

---

## 📬 Contact

- **Author:** [DINRAJ K DINESH](https://github.com/dinraj910)
- **Email:** dinrajdinesh564@gmail.com

---
