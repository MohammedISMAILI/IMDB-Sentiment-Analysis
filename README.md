# IMDB Sentiment Analysis (MLP From Scratch)

This project performs binary sentiment classification (positive vs. negative) on the IMDB movie reviews dataset using a **Multi-Layer Perceptron (MLP)** implemented **from scratch with NumPy** and trained using **gradient descent**.

## Objective
Build an MLP model (no deep learning frameworks) to predict whether a review is **positive** or **negative**, using **sentence-level polarity features** only:
- ReLU activation in hidden layer(s)
- Sigmoid activation in output layer
- Binary Cross-Entropy (BCE) loss
- Prediction threshold = 0.5

## Dataset
IMDB Dataset of 50K Movie Reviews (Kaggle):  
https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews

**Note:** The dataset is not included in this repo if you prefer not to upload it.  
If you include it locally, keep it in the project root as `IMDB Dataset.csv`.

## Feature Engineering
Each review is transformed into a 2D feature vector:
1. **VADER Compound Score** (range [-1, 1])
2. **TextBlob Polarity Score** (typically [-1, 1])

These sentence-level polarity features are compact, interpretable, and match the assignment constraint (no embeddings / no word-level vectors).

## Project Structure
IMDB-Sentiment-Analysis/
├── notebooks/
│ └── notebook.ipynb
├── results/
│ ├── metrics.txt
│ ├── ConfusionMatrix.png
│ ├── LossCurves.png
│ └── AccuracyCurves.png


## How to Run
1. Install dependencies (inside your activated environment):
```bash
pip install numpy pandas matplotlib scikit-learn nltk textblob
Run the notebook:

Open notebooks/notebook.ipynb in VS Code / Jupyter

Run all cells

Outputs:

Figures & metrics saved to: results/

Results (Example)

Your results/metrics.txt contains:

Accuracy

Precision / Recall / F1

Confusion matrix

Model configuration