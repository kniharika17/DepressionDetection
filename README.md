# NeuroLume - Interpretable Deep Learning for Linguistic Screening

NeuroLume is an academic research application designed to benchmark deep classification models on short-text social data for mental health screening (Depression Detection). It emphasizes **explainability** over black-box predictions, allowing researchers to inspect token-level weights and preprocessing pipelines using LIME and SHAP.

## Project Structure
- `app.py`: The main Flask application containing the web server, preprocessing pipelines, VADER guardrails, and Deep Fusion model inference.
- `Deep_Fusion.ipynb` / `Master.ipynb`: Jupyter notebooks documenting the rigorous data cleaning, training, and evaluation methodology of the deep learning models.
- `templates/` & `static/`: Frontend assets (HTML, CSS, JS) and documentation (research paper).
- `Dataset/`: Contains the cleaned, pre-processed datasets (`train.csv`, `val.csv`, `test.csv`) used to train the models.
  - *Note: External raw datasets (e.g., from Reddit and Twitter) are publicly available on Kaggle and have been excluded from this repository due to size constraints.*

## Running the Application
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. **Model Weights**: The trained `.pth` files (BERT-BiLSTM and MentalRoBERTa-Fusion) must be placed in a `Models/` directory in the project root. Due to size limitations, these weights are not included in the repository.
3. Start the Flask server:
   ```bash
   python app.py
   ```
4. Access the web interface at `http://localhost:5000`.

## Architecture Details
The inference pipeline utilizes a "Deep Fusion Ensemble":
- **Path A**: BERT-BiLSTM (Captures long-range bidirectional context).
- **Path B**: MentalRoBERTa-Fusion (Contextual representations combined with VADER sentiment heuristics).
- **Explainability**: Integrated LIME to highlight text regions with high target-class influence.
- **Safety Guardrails**: Implements strict situational complaint and extreme distress overrides to minimize false positives and false negatives.

*For internal academic research only. Not a clinical diagnostic tool.*
