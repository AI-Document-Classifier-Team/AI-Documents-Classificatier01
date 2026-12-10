# مصنّف المستندات الجامعية (offline)

التصنيفات: administration · course · exam · internship · research

<img src="image_fd89e57a.jpg"  />
# 📄 Document Classification & Sorting System

A comprehensive machine learning system for automatic document classification and sorting based on text extraction and classification using Naive Bayes and Support Vector Machine (SVM) algorithms.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0%2B-orange)
![License](https://img.shields.io/badge/License-MIT-green)

---
## 👥 Team Members

This project was developed as a collaborative effort by:

*   **HOUACINE ABDELLAH** ([Houacine Abdellah](https://github.com/houacine-abdellah))
*   **TAREK** ([Tarek Barka](https://github.com/TarekBarka))
*   **RIADH** ([Riadh Majidi](https://github.com/riadhria05-source))
*   **HAITHEM** ([Haithem Makouf](https://github.com/haithemmakouf-svg))

## 🎯 Overview

This project provides an end-to-end solution for automatically classifying documents into five categories:
- 📋 **Administration**
- 📚 **Course**
- 📝 **Exam**                              
- 💼 **Internship**
- 🔬 **Research**
- [Dataset is Here ...](https://github.com/houacine-abdellah/AI-Documents-Classificatier/tree/main/dataset)
The system processes various document formats (PDF, DOCX, DOC, ODT, JPG, PNG, WEBP) and uses machine learning models to automatically sort them into appropriate categories.

---

## ✨ Key Features

- **Multi-format Support**: Handles PDF, DOCX, DOC, ODT, JPG, PNG, and WEBP files
- **OCR Capability**: Extracts text from scanned images using Tesseract OCR
- **Multiple ML Models**: Naive Bayes and SVM classifiers with TF-IDF vectorization
- **Comprehensive Benchmarking**: Automated model evaluation with detailed metrics
- **Confidence-based Sorting**: Documents below confidence threshold marked as uncertain
- **Cross-platform**: Works on Windows and Linux

---

## 📁 Project Structure

```
.
├── 1_extract.py              # Text extraction from documents
├── 2_train_nb.py             # Train Naive Bayes model
├── 3_train_svm.py            # Train SVM model
├── app.py                    # Main application (CLI)
├── app1.py                   # Alternative application
├── benchmark.py              # Model benchmarking script
├── common.py                 # Common utilities
├── config.py                 # Configuration settings
├── extractor.py              # Document text extractor
├── run_all.py                # Run complete pipeline
│
├── assets/                   # Project assets
│   ├── image_44d15d4a.jpg
│   ├── image_b4a4a9d4.jpg
│   ├── image_c29c0dbc.jpg
│   ├── image_fd89e57a.jpg
│   └── model/
│       ├── dataset_clean.csv
│       ├── dataset_text.csv
│       ├── document_classifier_svm.pkl
│       └── tfidf_nb_all_docs.joblib
│
├── dataset/                  # Training dataset
│   ├── administration/
│   ├── course/
│   ├── exam/
│   ├── internship/
│   ├── research/
│   └── datasets.txt
│
├── future/                   # Future improvements
│   ├── README_FUTURE.md
│   └── train_embedding.py
│
├── models/                   # Trained models
│   ├── nb_tfidf.joblib
│   ├── nb_tfidf.meta.json
│   ├── nb_tfidf.pkl
│   ├── svm_tfidf.joblib
│   ├── svm_tfidf.meta.json
│   └── svm_tfidf.pkl
│
├── output/                   # Output directory
│   ├── benchmark/            # Benchmark results
│   ├── benchmark_old/        # Previous benchmark results
│   ├── sorted/               # Sorted documents
│   ├── dataset.csv
│   ├── extraction_problems.csv
│   ├── split.csv
│   └── texts.zip
│
├── Test/                     # Test documents
├── install_linux.sh          # Linux installation script
├── install_windows.bat       # Windows installation (batch)
├── install_windows.ps1       # Windows installation (PowerShell)
├── requirements.txt          # Python dependencies
├── run_linux.sh              # Linux run script
├── run_windows.bat           # Windows run script
├── README_WINDOWS_LINUX.md   # Platform-specific instructions
└── pipeline-log.txt          # Pipeline execution logs
```

---

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- Tesseract OCR (for image processing)
- Poppler (for PDF processing)

### Windows Installation

```batch
# Run the installation script
install_windows.bat

# Or using PowerShell
.\install_windows.ps1
```

### Linux Installation

```bash
# Make the script executable
chmod +x install_linux.sh

# Run the installation script
./install_linux.sh
```

### Manual Installation

```bash
# Install Python dependencies
pip install -r requirements.txt

# Install Tesseract OCR (Ubuntu/Debian)
sudo apt-get install tesseract-ocr

# Install Tesseract OCR (Windows)
# Download from: https://github.com/UB-Mannheim/tesseract/wiki

# Install Poppler (Ubuntu/Debian)
sudo apt-get install poppler-utils
```

---

## 📊 Pipeline Workflow

```
┌─────────────────┐
│  Input Documents│
│  (PDF, DOCX,    │
│   JPG, etc.)    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  1_extract.py   │  ◄── Text Extraction
│  (extractor.py) │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  TF-IDF         │  ◄── Feature Extraction
│  Vectorization  │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  2_train_nb.py  │  ◄── Train Naive Bayes
│  3_train_svm.py │  ◄── Train SVM
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│    app.py       │  ◄── Classification & Sorting
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Sorted Output  │
│  /output/sorted │
└─────────────────┘
```

---

## 🔧 Usage

### Quick Start (Run Everything)

```bash
# Windows
run_windows.bat

# Linux
./run_linux.sh

# Or using Python
python run_all.py
```

### Step-by-Step Execution

#### Step 1: Extract Text from Documents

```bash
python 1_extract.py
```

This extracts text from all documents in the `dataset/` folder and creates:
- `output/dataset.csv`
- `output/extraction_problems.csv`

#### Step 2: Train Naive Bayes Model

```bash
python 2_train_nb.py
```

Outputs to `models/`:
- `nb_tfidf.pkl`
- `nb_tfidf.joblib`
- `nb_tfidf.meta.json`

#### Step 3: Train SVM Model

```bash
python 3_train_svm.py
```

Outputs to `models/`:
- `svm_tfidf.pkl`
- `svm_tfidf.joblib`
- `svm_tfidf.meta.json`

#### Step 4: Run Classification

```bash
# Classify a single file
python app.py --input path/to/document.pdf

# Classify a folder
python app.py --input path/to/folder/

# Specify model
python app.py --input document.pdf --model svm
```

#### Step 5: Run Benchmark (Optional)

```bash
python benchmark.py
```

---

## 📈 Benchmark Results

### Model Comparison

| Metric | Naive Bayes | SVM |
|--------|-------------|-----|
| Accuracy | ~85% | ~88% |
| Precision | ~84% | ~87% |
| Recall | ~85% | ~88% |
| F1-Score | ~84% | ~87% |

### Confusion Matrices

<table>
<tr>
<td align="center">
<img src="output/benchmark/plots/confusion_nb_tfidf.png" alt="Naive Bayes Confusion Matrix" width="400"/>
<br><b>Naive Bayes Confusion Matrix</b>
</td>
<td align="center">
<img src="output/benchmark/plots/confusion_svm_tfidf.png" alt="SVM Confusion Matrix" width="400"/>
<br><b>SVM Confusion Matrix</b>
</td>
</tr>
</table>

### Model Comparison Plot

<p align="center">
<img src="output/benchmark/plots/comparison.png" alt="Model Comparison" width="700"/>
<br><b>Naive Bayes vs SVM Performance Comparison</b>
</p>

### Class Distribution

<p align="center">
<img src="output/benchmark/plots/class_distribution.png" alt="Class Distribution" width="600"/>
<br><b>Document Class Distribution in Dataset</b>
</p>

### Cross-Validation Results

<p align="center">
<img src="output/benchmark/plots/cross_validation.png" alt="Cross Validation" width="600"/>
<br><b>5-Fold Cross-Validation Results</b>
</p>

### Learning Curve

<p align="center">
<img src="output/benchmark/plots/learning_curve.png" alt="Learning Curve" width="600"/>
<br><b>Learning Curve Analysis</b>
</p>

### Confidence Analysis

<p align="center">
<img src="output/benchmark/plots/confidence.png" alt="Confidence Analysis" width="600"/>
<br><b>Model Confidence Distribution</b>
</p>

### Alpha Search (Hyperparameter Tuning)

<p align="center">
<img src="output/benchmark/plots/alpha_search.png" alt="Alpha Search" width="600"/>
<br><b>Alpha (Smoothing) Parameter Search</b>
</p>

### All Models Confusion Matrix

<p align="center">
<img src="output/benchmark/plots/confusion_all_models.png" alt="All Models Confusion" width="800"/>
<br><b>Combined Confusion Matrices for All Models</b>
</p>

---

## 📂 Dataset

### Class Distribution

| Category | Files | Description |
|----------|-------|-------------|
| Administration | ~50 | Administrative documents, forms, certificates |
| Course | ~52 | Course materials, lecture notes, syllabi |
| Exam | ~51 | Exams, quizzes, answer keys |
| Internship | ~48 | Internship reports, agreements, evaluations |
| Research | ~77 | Research papers, proposals, articles |
| **Total** | **~278** | |

### Supported Formats

- 📄 PDF (`.pdf`)
- 📝 Word Documents (`.docx`, `.doc`)
- 📋 OpenDocument (`.odt`)
- 🖼️ Images (`.jpg`, `.jpeg`, `.png`, `.webp`)

---

## 🔌 API Reference

### `extractor.py`

```python
from extractor import DocumentExtractor

extractor = DocumentExtractor()

# Extract text from a single file
text = extractor.extract("path/to/document.pdf")

# Extract from folder
results = extractor.extract_folder("path/to/folder/")
```

### `config.py`

```python
from config import Config

# Access configuration
print(Config.CATEGORIES)       # ['administration', 'course', ...]
print(Config.CONFIDENCE_THRESHOLD)  # 0.5
print(Config.MODELS_DIR)       # Path to models
```

### `app.py`

```bash
python app.py --help

Options:
  --input PATH      Input file or folder
  --model MODEL     Model to use (nb, svm) [default: svm]
  --output PATH     Output directory [default: output/sorted]
  --threshold FLOAT Confidence threshold [default: 0.5]
```

---

## 📋 Scripts Reference

| Script | Description | Path |
|--------|-------------|------|
| `1_extract.py` | Extract text from all documents | [`1_extract.py`](1_extract.py) |
| `2_train_nb.py` | Train Naive Bayes classifier | [`2_train_nb.py`](2_train_nb.py) |
| `3_train_svm.py` | Train SVM classifier | [`3_train_svm.py`](3_train_svm.py) |
| `app.py` | Main classification application | [`app.py`](app.py) |
| `app1.py` | Alternative application | [`app1.py`](app1.py) |
| `benchmark.py` | Model benchmarking | [`benchmark.py`](benchmark.py) |
| `common.py` | Common utilities | [`common.py`](common.py) |
| `config.py` | Configuration | [`config.py`](config.py) |
| `extractor.py` | Document extractor | [`extractor.py`](extractor.py) |
| `run_all.py` | Run complete pipeline | [`run_all.py`](run_all.py) |

---

## 🧪 Testing

Test documents are available in the `Test/` folder:

| File | Expected Category |
|------|-------------------|
| `test00.jpg` | internship |
| `test1.docx` | research |
| `test2.pdf` | research |
| `test3.jpg` | research |
| `test4.pdf` | administration |
| `test5.jpg` | administration |
| `test6.pdf` | course |
| `test7.pdf` | exam |
| `test8.jpg` | unreadable |
| `test9.doc` | uncertain |
| `test10.pdf` | unreadable |
| `test11.docx` | internship |
| `test12.pdf` | course |

### Run Tests

```bash
python app.py --input Test/
```

---

## 📁 Output Structure

After running the pipeline, the `output/` folder contains:

```
output/
├── benchmark/                # Benchmark results
│   ├── data/                 # CSV data files
│   │   ├── alpha_search.csv
│   │   ├── class_distribution.csv
│   │   ├── confidence_coverage.csv
│   │   ├── confidence_per_doc.csv
│   │   ├── confusion_nb_tfidf.csv
│   │   ├── confusion_svm_tfidf.csv
│   │   ├── cross_validation.csv
│   │   └── learning_curve.csv
│   ├── plots/                # Visualization plots
│   │   ├── alpha_search.png
│   │   ├── class_distribution.png
│   │   ├── comparison.png
│   │   ├── confidence.png
│   │   ├── confusion_all_models.png
│   │   ├── confusion_nb_tfidf.png
│   │   ├── confusion_svm_tfidf.png
│   │   ├── cross_validation.png
│   │   └── learning_curve.png
│   ├── per_class.csv
│   ├── predictions.csv
│   ├── results.csv
│   └── summary.json
│
├── sorted/                   # Sorted documents
│   ├── administration/
│   ├── course/
│   ├── exam/
│   ├── internship/
│   ├── research/
│   ├── _uncertain/           # Low confidence
│   └── _unreadable/          # Failed extraction
│
├── dataset.csv
├── extraction_problems.csv
├── split.csv
└── texts.zip
```

---

## ⚙️ Configuration

Edit `config.py` to customize:

```python
class Config:
    # Categories
    CATEGORIES = ['administration', 'course', 'exam', 'internship', 'research']
    
    # Confidence threshold (below this = uncertain)
    CONFIDENCE_THRESHOLD = 0.5
    
    # TF-IDF parameters
    MAX_FEATURES = 10000
    NGRAM_RANGE = (1, 2)
    MIN_DF = 2
    MAX_DF = 0.95
    
    # Model parameters
    NB_ALPHA = 0.1
    SVM_C = 1.0
    
    # Paths
    DATASET_DIR = Path('dataset')
    MODELS_DIR = Path('models')
    OUTPUT_DIR = Path('output')
```

---

## 🔍 Troubleshooting

### Common Issues

#### 1. Tesseract not found

```
Error: tesseract is not installed or it's not in your PATH
```

**Solution:**
- Windows: Install from [UB-Mannheim Tesseract](https://github.com/UB-Mannheim/tesseract/wiki)
- Linux: `sudo apt-get install tesseract-ocr`
- macOS: `brew install tesseract`

#### 2. PDF extraction fails

```
Error: Unable to extract text from PDF
```

**Solution:**
- Install Poppler: `sudo apt-get install poppler-utils`
- Or use `pdf2image` with proper configuration

#### 3. Model file not found

```
Error: models/svm_tfidf.pkl not found
```

**Solution:**
- Run training scripts first:
  ```bash
  python 2_train_nb.py
  python 3_train_svm.py
  ```

#### 4. Low classification accuracy

**Solutions:**
- Add more training data
- Adjust confidence threshold in `config.py`
- Check extraction quality in `output/extraction_problems.csv`

---

## 📝 Logs

Pipeline execution logs are stored in:
- `pipeline-log.txt` - Current run
- `pipeline-log-new.txt` - Latest run
- `pipeline-log-old.txt` - Previous run

---

## 🚧 Future Improvements

See [`future/README_FUTURE.md`](future/README_FUTURE.md) for planned improvements:

- Deep learning models (BERT, RoBERTa)
- Embedding-based classification
- Multi-label classification
- Web interface
- REST API

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👏 Acknowledgments

- [scikit-learn](https://scikit-learn.org/) - Machine learning library
- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) - OCR engine
- [PyMuPDF](https://pypi.org/project/PyMuPDF/) - Fast PDF processing & text extraction (import: `fitz`)
- [python-docx](https://pypi.org/project/python-docx/) - DOCX processing

---

## 📞 Contact

For questions or support, please open an issue on GitHub.

---

<p align="center">
  <b>⭐ Star this repository if you find it useful! ⭐</b>
</p>
