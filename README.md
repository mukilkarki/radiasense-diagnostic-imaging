# RadiaSense — Explainable Diagnostic Imaging Assistant

**Internship Project | Healthcare and Radiology AI**

RadiaSense is a Python and Streamlit application created to demonstrate how AI can support the review of chest X-ray and brain MRI studies. The project was designed around a regional network of 15 imaging centers that handles more than 2,000 chest X-rays and 500 brain MRIs each day.

The application brings together image visualization, Grad-CAM-style explanations, report drafting, healthcare data analysis, and basic machine-learning models. It is intended as a learning and portfolio project rather than a clinical product.

---

## What the Application Does

### 1. X-Ray and MRI Grad-CAM Studio

Users can upload a chest X-ray or brain MRI in PNG, JPG, or JPEG format. Six built-in sample studies are also included for testing without an external image.

The studio lets you:

- Compare ResNet-50, VGG-16, and ViT-B/16 activation patterns.
- View an original scan beside a Grad-CAM heatmap.
- Inspect an approximate localization area for highlighted findings.
- Review probability scores for several possible pathologies.
- Download a structured clinical report draft as a text file.

The sample cases include normal studies, pneumonia, cardiomegaly with pleural effusion, glioma, and Alzheimer's-related atrophy.

### 2. Hospital Network Data Analysis

The dashboard provides interactive analysis of a 1,500-study radiology dataset. Filters allow users to select modalities, triage categories, patient age ranges, and imaging centers.

The analysis covers:

- Pathology distribution
- Average radiologist turnaround time by center
- The relationship between lesion size and turnaround time
- Correlations between clinical and imaging variables
- Segmentation Dice scores, with a reference target above 95%
- Report BLEU-4 scores, with a reference target above 0.41

NumPy, Pandas, Matplotlib, and Seaborn are used to prepare and visualize the data.

### 3. Machine Learning Lab

The machine-learning section demonstrates several common scikit-learn workflows:

- **Logistic Regression** predicts whether a scan should be classified as normal or abnormal. It uses scaled features, a stratified train/test split, probability prediction, a confusion matrix, and a classification report.
- **Linear Regression** and **Decision Tree Regression** predict either turnaround time or severity score. The results include MAE, R-squared values, a regression line, and a visual decision tree.
- **K-Means clustering** separates studies into groups based on lesion characteristics, Grad-CAM activation, severity, and turnaround time.

These models help illustrate how different machine-learning methods handle classification, regression, and clustering tasks.

### 4. Live Triage Demonstration

Users can enter clinical and imaging values for a new observation and receive:

- A normal or abnormal classification
- An abnormality probability
- An estimated turnaround time or severity value
- A practical example of how trained models might support a triage workflow

The project also includes a proposed AWS and PyTorch deployment roadmap for a future production system.

---

## Project Structure

```text
radiasense-diagnostic-imaging/
├── app.py                     # Streamlit application
├── radiasense_dataset.csv     # 1,500-study sample dataset
├── requirements.txt           # Python dependencies
└── README.md                  # Project documentation
```

---

## Running the Project Locally

First, clone the repository and move into the project directory:

```bash
git clone https://github.com/<your-username>/radiasense-diagnostic-imaging.git
cd radiasense-diagnostic-imaging
```

Install the required packages:

```bash
pip install -r requirements.txt
```

Start the application:

```bash
streamlit run app.py
```

Streamlit will open the application in your browser. If it does not open automatically, use the local URL displayed in the terminal.

---

## Deploying to Streamlit Community Cloud

1. Create a public GitHub repository for the project.
2. Upload `app.py`, `requirements.txt`, `radiasense_dataset.csv`, and `README.md` to the repository root.
3. Open Streamlit Community Cloud at <https://share.streamlit.io>.
4. Select **New app**.
5. Choose the repository, the `main` branch, and `app.py` as the main file.
6. Click **Deploy**.

---

## Example Data Sources for Further Development

Potential datasets for extending the project include:

- NIH ChestX-ray14, which contains 112,000 chest X-ray images across 14 thoracic findings
- Kaggle brain tumor MRI datasets
- The COVID-19 Radiography Database
- The Open-I chest X-ray collection, which includes paired radiology reports

These resources could be used to train real models, but they should be processed under appropriate ethical, legal, and data-governance requirements.

---

## Clinical Notice

RadiaSense is an educational and internship portfolio project. It does not provide a confirmed medical diagnosis and is not a certified medical device.

The generated reports and predictions are demonstration outputs only. Any actual imaging result should be reviewed by a qualified, board-certified radiologist before decisions are made about patient care.
