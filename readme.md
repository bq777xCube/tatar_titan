# Titanic TensorFlow.js Web App Prompt

You are generating two separate files for a fully working, client-only web app (no server) that trains a shallow binary classifier for the Kaggle Titanic dataset using TensorFlow.js. The app must be ready to publish on GitHub Pages and run entirely in the browser.

Output exactly two code blocks, in this order:

- `index.html`
- `app.js`

Do not include any extra commentary outside those two code blocks.

---

## Functional scope (must-have)

### Data schema
- **Target**: `Survived` (0/1).
- **Features**: `Pclass`, `Sex`, `Age`, `SibSp`, `Parch`, `Fare`, `Embarked`.
- **Identifier (exclude from features)**: `PassengerId`.
- Ignore all other columns (e.g., Name, Ticket, Cabin) but parse CSV robustly (names contain commas/quotes).

### Data load & inspect
- Load `train.csv` and `test.csv` via `<input type="file">`.
- Parse CSV with Papa Parse (CDN) to correctly handle quoted commas and missing values.
- Show:
  - Preview table of first 10 rows of training data.
  - Dataset shape (rows × columns).
  - % missing per column (train set).
- Visualize with tfjs-vis:
  - Bar chart: survival rate by Sex.
  - Bar chart: survival rate by Pclass.

### Preprocessing
- From training data only, compute:
  - Age → impute median.
  - Fare → impute median.
  - Embarked → impute mode (choose among C, Q, S, skip nulls when computing).
- Standardize Age and Fare using training statistics (mean/std or median/std—choose one and be consistent).
- One-hot encode:
  - `Pclass ∈ {1,2,3}`
  - `Sex ∈ {male,female}`
  - `Embarked ∈ {C,Q,S}`
- Add toggle (checkbox) to include optional engineered features:
  - `FamilySize = SibSp + Parch + 1`
  - `IsAlone = Number(FamilySize === 1)`
- Produce:
  - `featuresTrain` as 2D tensor shape: `[N_train, n_features]`
  - `labelsTrain` as 1D tensor of 0/1
  - `featuresTest` as plain JS array for later tensorization (or tensor if you prefer)
- Print shapes to UI after preprocessing.

### Model
- `tf.sequential()`:
  - `Dense(16, activation='relu', inputShape=[n_features])`
  - `Dense(1, activation='sigmoid')`
- Compile with optimizer: `'adam'`, loss: `'binaryCrossentropy'`, metrics: `['accuracy']`
- Render a human-readable “Model Summary” card (layer types, output shapes, total params).

### Training
- Stratified 80/20 split on the training set by Survived (keep class ratios similar in train/val).
- Train for 50 epochs, batchSize 32.
- Add EarlyStopping on val_loss with patience: 5.
- Use tfjs-vis fitCallbacks to render live loss and accuracy curves.
- After training:
  - Keep validation features/labels and validation probabilities for evaluation.

### Metrics (interactive)
- Compute ROC curve on validation set (true labels vs probabilities).
- Plot ROC line chart with tfjs-vis and show AUC (trapezoidal approximation).
- Add a slider (0..1, step 0.01) to choose classification threshold.
- For the chosen threshold, compute and display:
  - Confusion matrix (TP, FP, TN, FN)
  - Accuracy, Precision, Recall, F1

### Inference & export
- Predict probabilities for test.csv.
- Apply threshold (default 0.5) to output Survived ∈ {0,1}.
- Provide two downloads:
  - `submission.csv` with PassengerId,Survived
  - `probabilities.csv` with PassengerId,Probability
- Also save the trained model via `model.save('downloads://titanic-tfjs')`.

### Deployment notes (in UI)
- Brief steps to publish to GitHub Pages.

---

## Technical requirements (must follow precisely)
- **CDNs (use latest):**
  - TensorFlow.js: `https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@latest`
  - tfjs-vis: `https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-vis@latest`
  - Papa Parse: `https://cdn.jsdelivr.net/npm/papaparse@latest`
- **Linking**: `index.html` must load the three scripts, then `<script src="app.js" defer></script>`.
- No syntax mistakes with template strings.
- No duplicate callbacks in `model.fit`.
- Flatten predictions correctly.
- Ensure numeric conversions.
- CSV parsing must be robust.
- Manage memory with `tf.tidy`.
- Responsive UI with clear button workflow.

---

## File 1: index.html (requirements)
- `<head>` includes viewport, title, minimal CSS, CDNs, `app.js defer`.
- `<body>` sections with IDs:
  - Data Load
  - Data Inspection
  - Preprocessing
  - Model Setup
  - Training
  - Evaluation Metrics
  - Prediction
  - Export
  - Deployment Notes

---

## File 2: app.js (requirements & structure)
- Globals & schema config
- CSV parsing helpers
- Inspect UI (preview, missing values, tfjs-vis charts)
- Preprocessing (impute, standardize, one-hot, engineered features)
- Stratified split
- Model build, summary
- Train with fitCallbacks + earlyStopping
- ROC, AUC, confusion matrix, metrics
- Predict & export
- Error handling & memory cleanup

---

## Acceptance checks
- Loads Kaggle Titanic CSVs robustly.
- No console errors.
- ROC + AUC render.
- Valid submission.csv + probabilities.csv.
- Model can be saved via downloads.
- UI buttons enforce workflow.
- Works on GitHub Pages.



# Titanic TensorFlow.js App — Logic Documentation

## 1) File parsing (why PapaParse, how it cleans data)

**Problem it solves:** Titanic CSV has quoted commas in the Name field (`"Braund, Mr. Owen Harris"`). `String.split(',')` breaks rows.  

**Fix:** PapaParse with  
- `header:true`  
- `dynamicTyping:true`  
- `skipEmptyLines:true`  

`dynamicTyping:true` converts numeric-looking strings to numbers (so you don’t get `"1"` as a string).  
Empty strings become `null` (we then normalize any `''` to `null`), which is important for imputation.  

**Outcome:** Rows line up correctly across columns; you don’t need to hand-roll CSV parsing.

---

## 2) Inspection (what we compute and why)

- **Preview (first 10 rows):** sanity check to catch schema mismatches.  
- **Shape:** rows × columns → verify correct file (train set has 891 rows).  
- **Missing % per column:** guides preprocessing (e.g., `Age` has many NaNs → impute with median).  
- **Quick EDA charts:** survival by Sex and Pclass using `tfjs-vis`. Confirms expected dominant signals.

---

## 3) Preprocessing (fitted on train, applied to both)

**Why fit on train only?** Prevent data leakage.  

**Imputation:**  
- `Age` → median  
- `Fare` → median  
- `Embarked` → mode  

**Standardization:**  
- Compute mean/std on train for Age & Fare.  
- Scale `(x - mean) / std`, fallback std=1 if zero.  

**Categorical one-hot (fixed domains):**  
- Pclass ∈ {1,2,3} → 3 cols  
- Sex ∈ {male,female} → 2 cols  
- Embarked ∈ {C,Q,S} → 3 cols  

**Engineered features (optional):**  
- FamilySize = SibSp + Parch + 1  
- IsAlone = 1 if FamilySize==1 else 0  

**Feature vector length:**  
- Base = 12  
- With family features = 14  

---

## 4) Stratified split (how and why)

**Why stratify?** Survived is imbalanced (~38%). Ensures val set has same ratio.  

**How:**  
- Separate indices for class 0/1.  
- Shuffle.  
- Take 80% train / 20% val per class.  
- Merge + shuffle.  

---

## 5) Model design (simple on purpose)

**Architecture:**  
Dense(16, relu) → Dense(1, sigmoid).  

**Compile:**  
- optimizer: `adam`  
- loss: `binaryCrossentropy`  
- metrics: `accuracy`  

Manual summary printed (since TF.js has no Keras `.summary()`).

---

## 6) Training loop (vis callbacks + early stopping)

- `fitCallbacks`: live plots of loss/acc vs val_loss/val_acc.  
- Early stopping: track best val_loss → restore best weights at end.  

---

## 7) Validation probabilities → metrics

- Predictions → flatten `[n,1]` tensor → array.  
- Slider threshold `t`: recompute TP, FP, TN, FN → Precision, Recall, F1, Accuracy.  
- ROC/AUC: sweep thresholds, trapezoidal integration.  

---

## 8) Test inference (same transforms, no leakage)

- Apply saved train stats to test rows.  
- Show first 10 predictions for sanity check.  

---

## 9) Exports (two CSVs + model)

- `submission.csv`: PassengerId,Survived (threshold=0.5).  
- `probabilities.csv`: PassengerId,Probability (6 decimals).  
- Model export: TF.js files downloaded via browser.  

---

## 10) Robustness (common footguns avoided)

- CSV edge cases: handled by PapaParse.  
- NaN/undefined: imputation + std fallback.  
- UI race conditions: buttons enabled sequentially.  
- Metrics rendering: triggered after training.  
- Prediction formatting: only call `.toFixed()` on scalars.  

---

## 11) Adapting to another dataset

- Update schema constants (TARGET, ID_COL, NUM_COLS, CAT_COLS, CATS).  
- Adjust imputation rules.  
- Keep deterministic feature order.  
- Swap charts for relevant categories.  

---

## 12) Interpreting results

- **Curves:** loss↓ + val_loss↓ = good. Divergence = overfit.  
- **AUC:**  
  - ~0.5 random  
  - 0.7–0.8 decent  
  - >0.85 strong  
- **Threshold:** depends on cost of FN vs FP.  

---

## 13) Why this design works for GitHub Pages

- 100% client-side (no server, no CORS).  
- CDN-only libs: TF.js, tfjs-vis, PapaParse.  
- Local file reads → privacy-friendly, offline-capable.  
