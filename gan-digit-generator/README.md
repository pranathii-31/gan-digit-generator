# Handwritten Digit Generator using GAN

This project demonstrates a **Generative Adversarial Network (GAN)** that generates handwritten digit images similar to the MNIST dataset.  
A simple **Flask-based web interface** is used to generate and display digits in real time on localhost.

---

## 🔹 Project Overview
- Generator creates handwritten digit images from random noise
- Discriminator distinguishes between real and fake images during training
- After training, only the Generator is used for inference
- A web UI allows users to generate new digits on demand

---

## 🔹 Technologies Used
- Python
- TensorFlow / Keras
- Flask
- NumPy
- Matplotlib
- HTML & CSS

---

## 🔹 Project Structure

---
gan-digit-generator/
├── app.py
├── gan_train.py
├── requirements.txt
├── templates/
│ └── index.html
├── static/
│ └── generated.png
└── README.md

---
## 🔹 How to Run the Project

### 1. Create virtual environment
```bash
python3 -m venv venv
source venv/bin/activate