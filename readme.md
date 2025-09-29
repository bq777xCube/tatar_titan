Prompt

You are generating two separate files for a fully working, client-only web app (no server) that trains a shallow binary classifier for the Kaggle Titanic dataset using TensorFlow.js. The app must be ready to publish on GitHub Pages and run entirely in the browser.

Output exactly two code blocks, in this order:

index.html

app.js

Do not include any extra commentary outside those two code blocks.

Functional scope (must-have)

Data schema

Target: Survived (0/1).

Features: Pclass, Sex, Age, SibSp, Parch, Fare, Embarked.

Identifier (exclude from features): PassengerId.

Ignore all other columns (e.g., Name, Ticket, Cabin) but parse CSV robustly (names contain commas/quotes).

Data load & inspect

Load train.csv and test.csv via <input type="file">.

Parse CSV with Papa Parse (CDN) to correctly handle quoted commas and missing values.

Show:

Preview table of first 10 rows of training data.

Dataset shape (rows × columns).

% missing per column (train set).

Visualize with tfjs-vis:

Bar chart: survival rate by Sex.

Bar chart: survival rate by Pclass.

Preprocessing

From training data only, compute:

Age → impute median.

Fare → impute median.

Embarked → impute mode (choose among C, Q, S, skip nulls when computing).

Standardize Age and Fare using training statistics (mean/std or median/std—choose one and be consistent).

One-hot encode:

Pclass ∈ {1,2,3}

Sex ∈ {male,female}

Embarked ∈ {C,Q,S}

Add toggle (checkbox) to include optional engineered features:

FamilySize = SibSp + Parch + 1

IsAlone = Number(FamilySize === 1)

Produce:

featuresTrain as 2D tensor shape: [N_train, n_features]

labelsTrain as 1D tensor of 0/1

featuresTest as plain JS array for later tensorization (or tensor if you prefer)

Print shapes to UI after preprocessing.

Model

tf.sequential():

Dense(16, activation='relu', inputShape=[n_features])

Dense(1, activation='sigmoid')

Compile with optimizer: 'adam', loss: 'binaryCrossentropy', metrics: ['accuracy']

Render a human-readable “Model Summary” card (layer types, output shapes, total params).

Training

Stratified 80/20 split on the training set by Survived (keep class ratios similar in train/val).

Train for 50 epochs, batchSize 32.

Add EarlyStopping on val_loss with patience: 5.

Use tfjs-vis fitCallbacks to render live loss and accuracy curves.

After training:

Keep validation features/labels and validation probabilities for evaluation.

Metrics (interactive)

Compute ROC curve on validation set (true labels vs probabilities).

Plot ROC line chart with tfjs-vis and show AUC (trapezoidal approximation).

Add a slider (0..1, step 0.01) to choose classification threshold.

For the chosen threshold, compute and display:

Confusion matrix (TP, FP, TN, FN)

Accuracy, Precision, Recall, F1

Inference & export

Predict probabilities for test.csv.

Apply threshold (default 0.5) to output Survived ∈ {0,1}.

Provide two downloads:

submission.csv with PassengerId,Survived

probabilities.csv with PassengerId,Probability

Also save the trained model via model.save('downloads://titanic-tfjs').

Deployment notes (in UI)

Brief steps to publish to GitHub Pages.

Technical requirements (must follow precisely)

CDNs (use latest):

TensorFlow.js: https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@latest

tfjs-vis: https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-vis@latest

Papa Parse: https://cdn.jsdelivr.net/npm/papaparse@latest

Linking: index.html must <script src="...tfjs...">, <script src="...tfjs-vis...">, <script src="...papaparse...">, then <script src="app.js" defer></script>.

No syntax mistakes with template strings: wrap all dynamic HTML in backticks (`...${x}...`) or proper quotes.

No duplicate callbacks property in model.fit options. Combine callbacks in a single array: [tfvis.fitCallbacks(...), tf.callbacks.earlyStopping(...)].

Flatten predictions correctly:

If model.predict(...).arraySync() yields [[p1],[p2],...], compare using pred[i][0]. Or use dataSync() on a squeezed tensor to get [p1,p2,...].

Numeric conversions:

Ensure Survived, Pclass, SibSp, Parch, Fare, Age become Numbers (0/1, ints, floats).

Make Sex and Embarked lower-case strings before one-hot.

CSV robustness:

Use Papa Parse with header: true, dynamicTyping: false, skipEmptyLines: true.

Trim headers/values.

Safely ignore columns not in the declared schema.

Memory hygiene:

Use tf.tidy where appropriate (rendering, per-epoch, ROC precompute can stay in JS).

Dispose tensors not needed anymore.

UI/UX:

Responsive layout with simple CSS.

Buttons: Load Data, Inspect Data, Preprocess Data, Create Model, Train, Predict, Export.

Disable/enable buttons to enforce the workflow.

Clear, concise status messages for each step and try/catch with user-friendly errors.

Stratified split (implementation hint):

Partition rows by label (0/1), shuffle each partition, take 80% for train, 20% for val, then concatenate.

File 1: index.html (requirements)

<head> includes meta viewport, title, minimal CSS (readable on mobile), the three CDN scripts, and deferred app.js.

<body> sections in this order (with IDs):

Data Load (#data-load): file inputs #train-file, #test-file, button #load-data-btn, div #data-status.

Data Inspection (#inspect): button #inspect-btn (disabled initially), divs #data-preview, #data-stats, #charts.

Preprocessing (#preprocessing): button #preprocess-btn (disabled), checkbox #add-family-features (checked by default), div #preprocessing-output.

Model Setup (#model): button #create-model-btn (disabled), div #model-summary.

Training (#training): button #train-btn (disabled), div #training-status.

Evaluation Metrics (#metrics):

Range input #threshold-slider (0..1 step 0.01, disabled) and span #threshold-value.

Cards: #confusion-matrix, #performance-metrics. Mention that charts appear in the tfjs-vis visor.

Prediction (#prediction): button #predict-btn (disabled), div #prediction-output.

Export (#export): button #export-btn (disabled), div #export-status.

Deployment Notes (#deployment): simple ordered list of GitHub Pages steps.

File 2: app.js (requirements & structure)

Implement as plain ES modules or classic script (no bundlers). Provide clear English comments. Follow this structure and naming (IDs must match HTML):

Globals & schema config

Keep references for raw arrays and tensors:

trainRows, testRows

X_train, y_train, X_val, y_val

X_test, passengerIds

model, history, valProbs

Constants:

TARGET = 'Survived'

ID = 'PassengerId'

NUMERIC = ['Age','Fare','SibSp','Parch']

CATEG = ['Pclass','Sex','Embarked']

Category domains:

PCLASS_DOM = [1,2,3]

SEX_DOM = ['male','female']

EMB_DOM = ['C','Q','S']

Bootstrap

Hook up onclick handlers for all buttons and the threshold slider.

Keep buttons disabled/enabled to enforce order.

CSV parsing with Papa Parse

Read file objects, Papa.parse(file, { header: true, skipEmptyLines: true, transform: v => v?.trim?.() ?? v }).

Store rows as plain objects.

Inspect UI

Build preview table (first 10 rows).

Shape string.

Missing % per column: count null, undefined, ''.

tfjs-vis bar charts (Sex, Pclass) using aggregated rates from the train rows.

Preprocessing helpers

toNumberOrNull(v), median(arr), mode(arr)

std(arr, mean), oneHot(value, domain) (returns fixed-length array)

Impute Age, Fare, Embarked from training stats only.

Standardize Age & Fare using training mean/std (store these stats and reuse for test).

Build feature vector in consistent order:

[zAge, zFare, SibSp, Parch, ...oneHot(Pclass), ...oneHot(Sex), ...oneHot(Embarked), (optional) FamilySize, IsAlone]


Ensure y is Number(0|1).

Stratified split

Shuffle positive and negative indices separately; slice 80/20; then concatenate.

Create tensors: X_train, y_train (1D), X_val, y_val (1D).

Model build & summary

Create/compile model.

Render a simple UL with layer names & output shapes; show model.countParams().

Train

Call model.fit(X_train, y_train, { epochs: 50, batchSize: 32, validationData: [X_val, y_val], callbacks: [ tfvis.show.fitCallbacks({ name: 'Training Performance' }, ['loss','acc','val_loss','val_acc'], { callbacks: ['onEpochEnd'] }), tf.callbacks.earlyStopping({ monitor: 'val_loss', patience: 5 }) ] })

After training, compute valProbs = model.predict(X_val).dataSync() (flat Float32Array).

Enable threshold slider and prediction/export buttons.

Metrics / Threshold UI

Slider updates confusion matrix & metrics:

Compare valProbs[i] >= threshold ? 1 : 0 to y_val.dataSync()[i].

Compute accuracy, precision, recall, F1 safely (avoid NaN on zero divisions).

ROC:

Precompute (FPR, TPR) over thresholds from 0..1 step 0.01.

AUC via trapezoids.

Plot with tfjs-vis line chart.

Predict & export

Build X_test tensor from preprocessed testRows, keep passengerIds.

Get probs = model.predict(X_test).dataSync().

Build arrays for submission.csv and probabilities.csv.

Trigger downloads via Blobs (UTF-8).

await model.save('downloads://titanic-tfjs').

Error handling

Wrap each step in try/catch and print friendly messages in status divs.

Guard against missing files, empty columns, non-numeric coercions.

Memory

Dispose intermediate tensors; reuse cached stats; avoid leaking tensors inside loops.

Acceptance checks (the code you output must satisfy)

Loads official Kaggle train.csv/test.csv without parsing errors (quoted names with commas are OK due to Papa Parse).

No console errors about template strings, duplicate callbacks, or comparing arrays to numbers.

ROC and AUC render; threshold slider updates CM/metrics instantly.

Produces valid submission.csv (two columns: PassengerId,Survived) and probabilities.csv (two columns: PassengerId,Probability).

Model can be saved via downloads.

UI buttons correctly enable/disable along the workflow.

Works when hosted on GitHub Pages.