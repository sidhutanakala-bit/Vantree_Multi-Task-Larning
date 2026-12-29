# Vantree MTL – Multi-Task Learning Based Emotion and Sarcasm Analysis

## 📌 Project Overview

Vantree MTL is a Natural Language Processing (NLP) project that uses Multi-Task Learning and Deep Learning techniques to analyse emotions and detect sarcasm in text.

The project aims to identify the emotional meaning of textual content while recognising sarcastic expressions. By learning multiple related tasks together, the model can analyse different aspects of human language.

## 🎯 Objectives

- To analyse emotions expressed in textual data.
- To identify sarcastic statements in text.
- To implement a Multi-Task Learning approach for multiple NLP tasks.
- To train and evaluate deep learning models.
- To provide predictions through a user-friendly web interface.

## 🛠️ Technologies Used

- **Programming Language:** Python
- **Domain:** Natural Language Processing (NLP)
- **Approach:** Multi-Task Learning
- **Deep Learning:** TensorFlow / Keras
- **Data Processing:** Python
- **Frontend:** HTML
- **Model Format:** Keras (.keras)

## ✨ Key Features

- Emotion analysis from textual input.
- Sarcasm detection in text.
- Multi-task learning-based prediction.
- Trained deep learning models.
- Web-based user interface.
- Prediction results and performance analysis.


## Model Architecture

![alt text](image.png)


## 📂 Project Structure

```text
Vantree_MTL/
│
├── 2018-E-c-En-test.txt
├── 2018-E-c-En-train.txt
├── best_vantree_mtl.keras
├── vantree_model.keras
├── vantree_model_cache.pkl
├── emoji_mapping.xlsx
├── extended_vantree.py
├── run_vantree.py
├── vantree_patch.py
├── requirements.txt
├── test_predictions.csv
├── task_performance_dashboard.png
├── web_ui/
│   └── index.html
│
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/sidhutanakala-bit/Vantree_MTL.git
```

### 2. Navigate to the project directory

```bash
cd Vantree_MTL
```

### 3. Create a virtual environment

```bash
python3 -m venv venv
```

### 4. Activate the virtual environment

For macOS:

```bash
source venv/bin/activate
```

### 5. Install the required dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the project

Use the project's configured entry point:

```bash
python run_vantree.py
```

## 📊 Model and Evaluation

The project includes trained Keras model files and prediction outputs for model evaluation.

- Training dataset: `2018-E-c-En-train.txt`
- Testing dataset: `2018-E-c-En-test.txt`
- Trained models: `.keras` files
- Prediction output: `test_predictions.csv`
- Performance dashboard: `task_performance_dashboard.png`

## 🚀 Future Enhancements

- Improve emotion and sarcasm prediction performance.
- Explore transformer-based NLP architectures.
- Support multiple languages.
- Develop a more interactive web application.
- Improve model generalisation across different text sources.

## 👨‍💻 Author

**BTech Computer Science and Engineering Student**

GitHub: [sidhutanakala-bit](https://github.com/sidhutanakala-bit)

## 🔗 Repository

[View Vantree MTL on GitHub](https://github.com/sidhutanakala-bit/Vantree_MTL)