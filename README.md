# 🍅 Tomato Leaf Disease Detection and Severity Assessment Using Deep Learning

## About the Project

Tomato plants are affected by different diseases that can reduce crop quality and yield. Identifying these diseases at an early stage and understanding their severity can help farmers take suitable actions.

This project aims to make tomato leaf disease identification easier using Deep Learning. It uses two types of images — **RGB images and Thermal images** — to identify diseases and assess their severity.

The RGB model focuses on identifying the disease, while the Thermal model focuses on assessing the severity level. These outputs are brought together through a fusion module to support a more informative prediction.

The project also includes a recommendation module, a web application and an IoT demonstration component.

## 🎯 Project Objectives

- Identify different tomato leaf diseases using RGB images.
- Assess disease severity using thermal images.
- Explore multimodal fusion of RGB and thermal model outputs.
- Provide useful recommendations based on prediction results.
- Develop a simple web interface for uploading images and viewing results.
- Demonstrate how environmental sensor data can be connected through an IoT setup.

## 🧠 Project Workflow

The project follows a multimodal deep learning approach.

1. An RGB leaf image is given to the RGB model for disease classification.
2. A thermal leaf image is given to the Thermal model for severity assessment.
3. The outputs from both models are processed through the fusion module.
4. The recommendation module provides relevant suggestions.
5. The web application displays the prediction results.

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Tomato Leaf Images] --> B[RGB Model]
    A --> C[Thermal Model]

    B --> D[Disease Classification]
    C --> E[Severity Assessment]

    D --> F[Fusion Module]
    E --> F

    F --> G[Recommendation Module]
    G --> H[Web Application]

    I[IoT Sensor Demonstration] --> H
```

## 🔬 Deep Learning Models

### 1. RGB-Based Disease Classification

The RGB model is designed to identify tomato leaf diseases from colour images.

- Model architecture: DINOv3 Vision Transformer (ViT-B/16).
- Number of disease categories: 10.
- Dataset size: 16,011 images.

**Disease categories:**

1. Bacterial Spot
2. Early Blight
3. Healthy
4. Late Blight
5. Leaf Mold
6. Mosaic Virus
7. Septoria Leaf Spot
8. Spider Mites
9. Target Spot
10. Yellow Leaf Curl Virus

### 2. Thermal-Based Severity Assessment

Thermal images are used to study leaf temperature patterns and assess the severity of the plant condition.

- Model architecture: DINOv3.
- Prediction categories:
  - Low Severity
  - Medium Severity
  - High Severity

The thermal model provides a separate severity assessment rather than replacing the RGB disease classification.

### 3. Multimodal Fusion

The fusion module is designed to bring together the information obtained from RGB disease classification and thermal severity assessment.

This helps provide a combined view of the disease condition instead of depending on only one type of image.

## 🌱 Recommendation Module

The recommendation module uses the prediction results to provide relevant suggestions for the identified disease and severity level.

Its purpose is to make the model output more useful and understandable to users.

## 🌐 Web Application

A web application is included to make the system easier to interact with.

The application is designed to support:

- Uploading tomato leaf images.
- Displaying disease classification results.
- Showing severity assessment results.
- Presenting combined prediction information.
- Displaying relevant recommendations.

## 📡 IoT Demonstration

The project also includes an IoT component to demonstrate the possible integration of environmental sensors.

The intended sensor parameters include:

- Temperature
- Humidity
- Soil moisture

**Note:** The IoT component is currently intended as a demonstration of sensor connectivity and integration. It should not be interpreted as a fully deployed real-time agricultural monitoring system.

## 📁 Project Structure

```text
Tomato_AI_Project/
│
├── Fusion/
│
├── IoT/
│
├── Recommendations/
│
├── RGB_Model/
│   ├── dataset/
│   ├── models/
│   ├── training/
│   ├── splits/
│   └── predict_rgb.py
│
├── Thermal_Model/
│   ├── models/
│   ├── training/
│   └── prediction/
│
├── Website/
│   ├── static/
│   ├── templates/
│   ├── app.py
│   └── requirements.txt
│
├── .gitignore
└── README.md
```

*Note: This is a simplified view of the main project folders. Individual files and subfolders may vary.*

## 🛠️ Technologies Used

| Area | Technology |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| RGB Model | DINOv3 ViT-B/16 |
| Thermal Model | DINOv3 |
| Image Processing | Python image-processing libraries |
| Frontend | HTML, CSS, JavaScript |
| Backend | Python / Flask |
| IoT Demonstration | Temperature, humidity and soil moisture sensors |
| Version Control | Git and GitHub |

## ⚙️ Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Tomato_AI_Project.git
```

### 2. Navigate to the Project

```bash
cd Tomato_AI_Project
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
cd Website
pip install -r requirements.txt
```

### 5. Run the Web Application

```bash
python app.py
```


## 🚀 Future Enhancements

- Improve disease classification and severity assessment performance.
- Further evaluate RGB and thermal multimodal fusion.
- Integrate real-time sensor readings from physical IoT hardware.
- Improve the recommendation system.
- Enhance the web application's usability.
- Explore deployment on edge devices for agricultural applications.

## 👩‍💻 Project Information

**Project Title:** Tomato Leaf Disease Detection and Severity Assessment Using Deep Learning

**Domain:** Deep Learning | Computer Vision | Agriculture | IoT

**Institution:** SSN College of Engineering

---

*This project is developed to explore how deep learning and multimodal image analysis can support tomato plant disease identification and severity assessment.*
