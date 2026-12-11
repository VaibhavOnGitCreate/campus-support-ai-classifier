<div align="center">

# ✦ CAMPUS SUPPORT AI CLASSIFIER ✦

### Turning student concerns into the right support pathway.

A local machine-learning application that classifies university support tickets into the department best suited to handle them — with confidence-aware routing and a manual-review path for uncertain requests.

<br/>

![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Local_Web_App-000000?style=for-the-badge&logo=flask&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine_Learning-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![TF--IDF](https://img.shields.io/badge/NLP-TF--IDF-7B61FF?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Academic_Prototype-16A085?style=for-the-badge)

<br/>

**Academics**　·　**Hostel**　·　**Technical Support**　·　**Administration**

<br/>

*Built for the GDG on Campus, VIT Bhopal University — Artificial Intelligence and Machine Learning Team task round.*

</div>

---

## ◈ The idea

A student should not have to know the university's internal department structure just to get help.

A message such as *“The Wi-Fi in my hostel room keeps disconnecting”* mentions a hostel, but the issue itself is a network fault. A missing fee receipt is an administrative concern, while a broken university portal that prevents a payment is a technical concern.

**Campus Support AI Classifier** takes a short student complaint or query, analyses its text, predicts the most relevant support category, and shows how confident the model is. When the request is unclear, too short, outside the student-support domain, or appears to cross department boundaries, the system recommends manual review instead of blindly assigning it.

The project is designed as an explainable, reproducible machine-learning workflow — not as a black-box chatbot. Both classifiers are trained locally from the included dataset. No external language-model API is used to make the classification.

## ✧ At a glance

| Area | Implementation |
|:--|:--|
| Problem | Route student support requests to the appropriate department |
| Input | A short natural-language complaint or query |
| Output | Predicted category, confidence, class probabilities, and review decision |
| Categories | Academics, Hostel, Technical Support, Administration |
| Baseline model | Multinomial Naive Bayes |
| Alternative model | Logistic Regression |
| Text features | TF-IDF word unigrams and bigrams |
| Interface | Flask web application with separate HTML and CSS |
| API | JSON endpoint at `/api/predict` |
| Model lifecycle | `main.py` checks existing models and trains when needed |
| Manual review | Confidence, probability-margin, relevance, length, and overlap rules |
| Runtime | Localhost — no cloud service required for predictions |

## ◈ How it works

```mermaid
flowchart TD
    A[Student enters a support request] --> B[Flask interface / API]
    B --> C[Text cleaning]
    C --> D[Selected trained classifier]
    D --> E[Predicted category + probabilities]
    E --> F{Manual-review rules}
    F -->|Clear and confident| G[Automatic category suggestion]
    F -->|Uncertain / ambiguous / irrelevant| H[Manual review recommended]
    G --> I[Result shown to the student]
    H --> I
```

The classifier predicts one of the four supported categories. A separate decision layer then checks whether that prediction should be treated as suitable for automatic routing or sent for human review.

> **Important:** The application provides a routing recommendation. It does not submit a ticket to a live university department, access university systems, or replace a human support team.

## ✦ Supported categories

The label is based on the **primary department or service that should act**, not merely on a place or system mentioned in the request.

| Category | Route a request here when the main issue concerns… | Example |
|:--|:--|:--|
| `academics` | Courses, classes, attendance decisions, examinations, assessments, grades, academic advising, faculty, and project supervision | “My internal assessment marks are missing.” |
| `hostel` | Accommodation, room allocation, mess, housekeeping, warden permissions, resident facilities, and physical hostel maintenance | “The water supply in my hostel bathroom has stopped.” |
| `technical_support` | Devices, software, account access, networks, authentication, portals, LMS/ERP malfunctions, printers, projectors, and technical faults | “The university portal shows a server error when I log in.” |
| `administration` | Fees, payments, refunds, official records, identity cards, certificates, admissions, scholarships, and document processing | “I need a corrected fee receipt.” |

### Boundary examples

Some requests contain words associated with more than one department. The main issue determines the label; genuinely overlapping requests should be reviewed by a person.

| Student request | Expected primary route | Why |
|:--|:--|:--|
| “My revaluation request has not been processed.” | Academics | The requested action concerns assessment results. |
| “The Wi-Fi in my hostel room is not working.” | Technical Support | The location is the hostel; the fault is the network. |
| “My scholarship verification is still pending.” | Administration | The request concerns document and scholarship processing. |
| “The payment page crashes before I can pay my fees.” | Technical Support | The immediate fault is the payment portal. |
| “My fee receipt has the wrong student details.” | Administration | The request concerns an official financial record. |

The repository includes `dataset/LABELING_GUIDE.md` with the routing policy used for the training labels.

## ◈ Models and text processing

Two conventional machine-learning classifiers are trained and compared using the same fixed data split.

### 1. Multinomial Naive Bayes — baseline

A lightweight probabilistic classifier commonly used for text categorisation. It provides a useful baseline and trains quickly on sparse TF-IDF features.

### 2. Logistic Regression — alternative

A linear classifier that learns category boundaries from the TF-IDF feature vectors. It also exposes class probability estimates used by the prediction and review layers.

### Shared feature pipeline

| Setting | Current configuration |
|:--|:--|
| Text normalization | HTML entity decoding, HTML-tag removal, URL replacement, lowercase conversion, punctuation cleanup, whitespace normalization |
| Vectorization | `TfidfVectorizer` |
| N-gram range | `(1, 2)` — unigrams and bigrams |
| Maximum features | `12,000` |
| Minimum document frequency | `1` |
| Sublinear term frequency | Enabled |
| Naive Bayes smoothing | `alpha = 0.5` |
| Logistic Regression iterations | `max_iter = 2000` |
| Logistic Regression class weights | `balanced` |
| Random seed | `42` |

Each model is a scikit-learn pipeline. The TF-IDF vectorizer is fitted on the training partition only, then applied to the holdout data. This prevents the vectorizer from learning vocabulary statistics from the test partition.

## ✧ Dataset

The bundled primary dataset is `dataset/support_tickets.csv`.

| Category | Retained examples | Added synthetic examples | Total |
|:--|--:|--:|--:|
| Academics | 112 | 1,000 | 1,112 |
| Hostel | 112 | 1,000 | 1,112 |
| Technical Support | 112 | 1,000 | 1,112 |
| Administration | 112 | 1,000 | 1,112 |
| **Total** | **448** | **4,000** | **4,448** |

The main CSV retains these columns:

| Column | Meaning |
|:--|:--|
| `text` | Student support request text |
| `category` | One of the four target labels |
| `source` | Provenance label for the row |

The retained 448 examples comprise the uploaded contribution, the earlier project-generated examples, and curated boundary examples. The 4,000-row expansion is synthetic and was created from authored scenario families with wording and context variations.

### Dataset companion files

| File | Purpose |
|:--|:--|
| `dataset/support_tickets.csv` | Main labelled four-category training dataset |
| `dataset/original_student_support_tickets.csv` | Preserved original dataset before expansion |
| `dataset/source/` | Source datasets retained for traceability |
| `dataset/ticket_groups.csv` | Maps related scenario variants to group IDs for the split |
| `dataset/ambiguous_test_cases.csv` | Separate ambiguous requests for manual-review testing |
| `dataset/irrelevant_test_cases.csv` | Separate out-of-domain requests for manual-review testing |
| `dataset/dataset_quality_report.json` | Dataset counts and automated quality-check summary |
| `dataset/generate_dataset.py` | Dataset generation script |
| `dataset/LABELING_GUIDE.md` | Category definitions and boundary rules |

The ambiguous and irrelevant test files are **not** included in the four-category training corpus. The `source` field is for traceability and must not be used as a model feature.

### Data quality and limitations

The supplied quality report records 4,448 primary examples, balanced category counts, no missing values, no invalid category labels, and no normalized exact duplicates in the final dataset. The generator also applied a character n-gram TF-IDF similarity filter to reject candidates that were too close to existing examples.

Automated checks do not prove that every synthetic label is semantically perfect. Scenario-based generation can still create recurring phrasing or overly familiar patterns. The quality report explicitly records that automated validation is not a substitute for human label review. Review the labels and add a separately collected, anonymised set of real campus requests before using the system operationally.

## ◈ Evaluation

The repository includes evaluation artifacts generated from the fixed holdout set. The current checked-in results are:

| Model | Accuracy | Macro F1 |
|:--|--:|--:|
| Multinomial Naive Bayes | **98.99%** | **98.99%** |
| Logistic Regression | **98.88%** | **98.88%** |

These figures describe performance on the included, predominantly synthetic dataset and its current holdout split. They are **not** a guarantee of 99% accuracy on real student requests. Real-world language, unseen campus processes, spelling variation, and distribution changes may reduce performance. The model should be independently validated on real, anonymised tickets before deployment.

### Evaluation artifacts

| File | Contents |
|:--|:--|
| `results/evaluation_results.json` | Accuracy, macro F1, per-class metrics, and confusion matrices |
| `results/confusion_matrix_naive_bayes.png` | Naive Bayes confusion matrix |
| `results/confusion_matrix_logistic_regression.png` | Logistic Regression confusion matrix |
| `results/incorrect_predictions_naive_bayes.csv` | Naive Bayes holdout errors |
| `results/incorrect_predictions_logistic_regression.csv` | Logistic Regression holdout errors |
| `results/test_set.csv` | Fixed holdout examples and labels |
| `results/split_metadata.json` | Split seed, size, category counts, and grouping details |

### Examples of observed classification errors

The following are examples recorded in the current Naive Bayes holdout error file. They are useful because they show where category vocabulary overlaps:

| Actual category | Predicted category | Ticket excerpt | Possible reason |
|:--|:--|:--|:--|
| Technical Support | Academics | “Classroom mic is giving feedback noise…” | Words such as *classroom* and *faculty* may pull the prediction toward academics, although the central problem is audio equipment. |
| Academics | Administration | “The examination form is blocked because my course attendance has not been updated.” | The word *form* suggests administration, while the root issue concerns academic attendance. |
| Administration | Academics | “Smartcard recharge for canteen not reflecting in my balance.” | Campus and canteen context may overlap with general student-life language, while the primary action concerns a balance or transaction record. |

These explanations are plausible interpretations of the observed errors, not proof of the model's internal reasoning. The corresponding CSV files contain the full ticket text, actual label, predicted label, and confidence for error analysis.

## ✦ Confidence and manual review

A high class score alone does not guarantee that a request belongs to the supported domain. The application therefore uses a separate review gate after the classifier produces its probabilities.

A request is flagged for manual review when **any** of the following conditions is met:

| Rule | Current condition | Reason |
|:--|:--|:--|
| Very short input | Fewer than 4 cleaned tokens | There may not be enough context to route it reliably. |
| No domain signal | No recognised student-support terms are found | The request may be unrelated to university support. |
| Cross-department cues | Known combinations of department and service terms are present | The request may involve more than one service owner. |
| Low top confidence | Highest class probability is below `0.65` | The model's leading class score is too low. |
| Small probability margin | Difference between the top two class scores is below `0.12` | Two categories are competing closely. |

The implementation is in `src/predict.py`. The thresholds and keyword rules are prototype heuristics; they should be calibrated against representative campus data and the cost of incorrect routing. A classifier can still be confidently wrong, so human oversight remains important.

### Manual-review test sets

The repository contains 100 ambiguous cases and 100 irrelevant/out-of-domain cases in separate CSV files. In the current evaluation artifacts, both classifiers routed all 100 cases in each file to manual review. This result applies only to these supplied test examples and must not be interpreted as a general guarantee of out-of-domain detection.

The evaluation summary is saved to `results/manual_review_evaluation.json`; any missed review cases are written to `results/manual_review_misses.csv`.

## ◈ Application

The web application is built with Flask. Its page markup and visual styling are kept separately so that the interface can be changed without mixing presentation code into the prediction logic.

- `app/app.py` — Flask routes, form handling, and JSON API.
- `app/templates/index.html` — HTML template.
- `app/static/style.css` — CSS styles.
- `src/predict.py` — model loading, prediction, confidence extraction, and manual-review decision.

The interface lets a user choose either classifier, enter a support request, and inspect the predicted category, confidence, class probabilities, and manual-review status.

## ✧ Quick start — Windows

### 1. Clone the repository

```powershell
git clone https://github.com/<your-username>/campus-support-ai-classifier.git
cd campus-support-ai-classifier
```

Replace `<your-username>` with the GitHub account that hosts the repository.

### 2. Create and activate a virtual environment

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

If PowerShell blocks virtual-environment activation, run this in the current PowerShell window and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 4. Start the application

```powershell
python main.py
```

Open the local application in your browser:

**http://127.0.0.1:5000**

Press `CTRL + C` in the terminal to stop the server.

### Alternative: Windows launcher

After dependencies have been installed in `.venv`, double-click `run.bat` or run:

```powershell
.\run.bat
```

The launcher creates `.venv` if it is missing, applies numerical-library thread limits, starts `main.py`, waits for the Flask health endpoint, and opens the browser when the local server responds. It does not install the Python dependencies automatically.

## ◈ The one-command workflow: `main.py`

`main.py` is the normal project entry point. It keeps the startup process simple:

1. Checks whether the main dataset is present.
2. Checks whether both model files and model metadata are present.
3. Compares the stored dataset SHA-256 hash with the current CSV.
4. Attempts to load both models to verify that they are readable.
5. Trains both classifiers if a model is missing, invalid, or out of date.
6. Generates evaluation and manual-review reports when needed.
7. Starts the Flask application on `127.0.0.1:5000`.

If both saved models match the current dataset and load correctly, training is skipped.

### Force a retraining run

Delete the following files and run `python main.py` again:

```text
models/model_metadata.json
models/naive_bayes.joblib
models/logistic_regression.joblib
```

The models will be recreated from `dataset/support_tickets.csv`.

### Run individual stages (optional)

The normal workflow does not require these commands, but they are available for development and debugging:

```powershell
# Train both classifiers
python -m src.train

# Evaluate the fixed holdout set
python -m src.evaluate

# Evaluate the manual-review test sets
python -m src.evaluate_manual_review

# Run the test suite
python -m unittest discover -s tests -v
```

## ✦ JSON API

The Flask app exposes a JSON prediction endpoint.

### `POST /api/predict`

Example PowerShell request:

```powershell
$body = @{
    text  = "The water supply in my hostel room has stopped."
    model = "logistic_regression"
} | ConvertTo-Json

Invoke-RestMethod `
    -Method Post `
    -Uri "http://127.0.0.1:5000/api/predict" `
    -ContentType "application/json" `
    -Body $body
```

Supported model values:

- `logistic_regression`
- `naive_bayes`

Illustrative response shape:

```json
{
  "ticket": "The water supply in my hostel room has stopped.",
  "predicted_category": "hostel",
  "confidence": 0.92,
  "status": "automatically_classified",
  "manual_review": false,
  "review_reason": "The prediction passed the confidence and relevance checks.",
  "category_probabilities": {
    "academics": 0.02,
    "hostel": 0.92,
    "technical_support": 0.04,
    "administration": 0.02
  }
}
```

The probability values above are illustrative and are not a live prediction.

### `GET /health`

Use this endpoint to check whether both model files are available:

```powershell
Invoke-RestMethod http://127.0.0.1:5000/health
```

## ◈ Project structure

```text
campus-support-ai-classifier/
│
├── main.py                              # Checks models, trains if needed, starts Flask
├── run.bat                              # Windows launcher with browser auto-open
├── requirements.txt                     # Python dependencies
├── README.md
│
├── dataset/
│   ├── support_tickets.csv              # 4,448 labelled examples
│   ├── original_student_support_tickets.csv
│   ├── ticket_groups.csv                # Scenario-group mapping for split control
│   ├── ambiguous_test_cases.csv         # Separate manual-review test data
│   ├── irrelevant_test_cases.csv         # Separate out-of-domain test data
│   ├── dataset_quality_report.json
│   ├── LABELING_GUIDE.md
│   ├── generate_dataset.py
│   └── source/                           # Source datasets retained for traceability
│
├── models/
│   ├── naive_bayes.joblib
│   ├── logistic_regression.joblib
│   └── model_metadata.json              # Dataset hash and training metadata
│
├── src/
│   ├── preprocessing.py                 # Shared deterministic text cleaning
│   ├── train.py                         # Split, pipelines, and model training
│   ├── evaluate.py                      # Holdout metrics and confusion matrices
│   ├── evaluate_manual_review.py        # Ambiguous/irrelevant input evaluation
│   ├── predict.py                       # Inference and review rules
│   └── merge_dataset.py                 # Dataset merge utility
│
├── app/
│   ├── app.py                           # Flask routes and API
│   ├── templates/
│   │   └── index.html                   # Interface markup
│   └── static/
│       └── style.css                    # Interface styling
│
├── results/
│   ├── evaluation_results.json
│   ├── manual_review_evaluation.json
│   ├── split_metadata.json
│   ├── test_set.csv
│   ├── incorrect_predictions_*.csv
│   └── confusion_matrix_*.png
│
└── tests/
    ├── test_dataset_quality.py
    ├── test_predictions.py
    └── test_flask_app.py
```

## ✧ Reproducibility and leakage control

The training script uses a fixed random seed of `42` and a holdout of approximately 20% of the dataset. Because the expanded data contains related synthetic scenario variants, the project uses `StratifiedGroupKFold` when `dataset/ticket_groups.csv` is available. The first fold is selected as the fixed holdout, and all rows belonging to a scenario group remain together in either training or test data.

The training script also:

- checks that the dataset contains the `text` and `category` columns;
- validates the four expected category labels;
- writes the holdout examples to `results/test_set.csv`;
- records the split details in `results/split_metadata.json`;
- fits TF-IDF only on the training partition;
- saves models and metadata, including a SHA-256 hash of the training CSV.

This makes the split repeatable with the supplied dataset and group mapping. If the dataset or grouping file is changed, regenerate and review the split and evaluation artifacts before comparing results.

## ◈ Tests

Run the included tests from the repository root:

```powershell
python -m unittest discover -s tests -v
```

The tests cover text cleaning, URL and HTML handling, manual-review rules, prediction input validation, and Flask page/API behavior. The Flask tests require the dependencies in `requirements.txt` to be installed.

## ✦ Acknowledgements

This project uses open-source Python libraries and tools, including:

- **Python** — application and training code.
- **pandas** — dataset loading and preparation.
- **scikit-learn** — TF-IDF, Naive Bayes, Logistic Regression, data splitting, and metrics.
- **joblib** — saving and loading trained model pipelines.
- **matplotlib** — confusion-matrix visualizations.
- **Flask** — local web interface and JSON API.

The classifiers are trained locally using the included labelled data. No external language-model API is used as a substitute for the required model-training process. Any additional code, datasets, or assets added during further development should be acknowledged in the repository.

## ◈ Limitations and responsible use

- The current dataset is predominantly synthetic; high holdout metrics on it may not transfer to real university tickets.
- Some requests naturally involve multiple departments. The system can recommend review, but it cannot make every routing decision correctly.
- Model probability scores are useful signals, not guaranteed calibrated probabilities or measures of truth.
- The keyword and overlap rules are heuristics and may need updating as campus terminology changes.
- No real student identity, contact information, or confidential university record should be added to a public repository.
- Before operational use, evaluate the system on a representative, anonymised real-world dataset and have support staff review its failure cases.

## ✧ Roadmap

- [ ] Collect a consented, anonymised sample of real student support requests.
- [ ] Have category labels reviewed by people familiar with university support workflows.
- [ ] Calibrate confidence and probability-margin thresholds against real routing costs.
- [ ] Add a review queue with an explicit human decision and correction workflow.
- [ ] Monitor category-level precision, recall, and manual-review rates over time.
- [ ] Add more departments only after collecting enough representative labelled data.

---

<div align="center">

### Built to make campus support a little clearer. ✦

*Classify thoughtfully. Review uncertainty. Route responsibly.*

</div>
