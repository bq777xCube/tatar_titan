// app.js
// ======= Global state =======
let trainData = null;
let testData = null;

let preprocessedTrain = null;  // {X: tf.Tensor2D, y: tf.Tensor1D}
let preprocessedTest = null;   // {X: number[][], ids: any[]}

let model = null;
let bestWeights = null;

let valProbs = null;           // Float32Array
let valLabels = null;          // Float32Array

// Schema (swap here for other datasets)
const TARGET = 'Survived';
const ID_COL = 'PassengerId';
const NUM_COLS = ['Age', 'Fare', 'SibSp', 'Parch'];
const CAT_COLS = ['Pclass', 'Sex', 'Embarked'];

// Fixed category domains for one-hot
const CATS = {
  Pclass: [1, 2, 3],
  Sex: ['male', 'female'],
  Embarked: ['C', 'Q', 'S'],
};

// ======= Helpers =======
const $ = (id) => document.getElementById(id);

function readFileAsText(file) {
  return new Promise((resolve, reject) => {
    const fr = new FileReader();
    fr.onload = (e) => resolve(e.target.result);
    fr.onerror = () => reject(new Error('Failed to read file'));
    fr.readAsText(file);
  });
}

function parseCSVWithPapa(text) {
  const res = Papa.parse(text, {
    header: true,
    skipEmptyLines: true,
    dynamicTyping: true,
    transformHeader: (h) => (h || '').trim(),
  });
  if (res.errors && res.errors.length) {
    console.warn('Papa errors:', res.errors);
  }
  // Normalize empty strings to null
  return res.data.map((row) => {
    const obj = {};
    for (const k in row) {
      const v = row[k];
      obj[k] = (v === '') ? null : v;
    }
    return obj;
  });
}

function createTable(rows) {
  if (!rows.length) return document.createElement('div');
  const table = document.createElement('table');
  const thead = document.createElement('thead');
  const trh = document.createElement('tr');
  Object.keys(rows[0]).forEach((k) => {
    const th = document.createElement('th');
    th.textContent = k;
    trh.appendChild(th);
  });
  thead.appendChild(trh);
  table.appendChild(thead);

  const tbody = document.createElement('tbody');
  rows.forEach((r) => {
    const tr = document.createElement('tr');
    Object.keys(rows[0]).forEach((k) => {
      const td = document.createElement('td');
      const val = r[k];
      td.textContent = (val === null || val === undefined) ? 'NULL' : String(val);
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });
  table.appendChild(tbody);
  return table;
}

function median(arr) {
  const a = arr.filter((x) => x !== null && x !== undefined && !Number.isNaN(x)).slice().sort((x, y) => x - y);
  if (!a.length) return 0;
  const m = Math.floor(a.length / 2);
  return (a.length % 2) ? a[m] : (a[m - 1] + a[m]) / 2;
}

function meanStd(arr) {
  const a = arr.filter((x) => x !== null && x !== undefined && !Number.isNaN(x));
  if (!a.length) return { mean: 0, std: 1 };
  const mean = a.reduce((s, v) => s + v, 0) / a.length;
  const variance = a.reduce((s, v) => s + Math.pow(v - mean, 2), 0) / a.length;
  const std = Math.sqrt(variance) || 1;
  return { mean, std };
}

function mode(arr) {
  const a = arr.filter((x) => x !== null && x !== undefined);
  if (!a.length) return null;
  const freq = {};
  let best = null, bestC = 0;
  a.forEach((v) => {
    freq[v] = (freq[v] || 0) + 1;
    if (freq[v] > bestC) { best = v; bestC = freq[v]; }
  });
  return best;
}

function oneHot(value, domain) {
  const idx = domain.findIndex((d) => d === value);
  return domain.map((_, i) => (i === idx ? 1 : 0));
}

// Shuffle array in-place
function shuffle(a) {
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

// ======= UI wiring =======
window.addEventListener('DOMContentLoaded', () => {
  $('load-data-btn').addEventListener('click', loadData);
  $('inspect-btn').addEventListener('click', inspectData);
  $('preprocess-btn').addEventListener('click', preprocessData);
  $('create-model-btn').addEventListener('click', createModel);
  $('train-btn').addEventListener('click', trainModel);
  $('predict-btn').addEventListener('click', predictOnTest);
  $('export-btn').addEventListener('click', exportResults);
  $('threshold-slider').addEventListener('input', () => {
    $('threshold-value').textContent = parseFloat($('threshold-slider').value).toFixed(2);
    if (valProbs && valLabels) updateMetrics();
  });
});

// ======= 1) Load data =======
async function loadData() {
  const trainFile = $('train-file').files[0];
  const testFile = $('test-file').files[0];
  if (!trainFile || !testFile) {
    alert('Please upload both training and test CSV files.');
    return;
  }
  $('data-status').textContent = 'Loading...';
  try {
    const [trainTxt, testTxt] = await Promise.all([readFileAsText(trainFile), readFileAsText(testFile)]);
    trainData = parseCSVWithPapa(trainTxt);
    testData = parseCSVWithPapa(testTxt);
    $('data-status').textContent = `Loaded! Train: ${trainData.length} rows, Test: ${testData.length} rows`;
    $('inspect-btn').disabled = false;
  } catch (e) {
    console.error(e);
    $('data-status').textContent = `Error loading data: ${e.message}`;
  }
}

// ======= 2) Inspect =======
async function inspectData() {
  if (!trainData || !trainData.length) return alert('Load data first.');
  const preview = trainData.slice(0, 10);
  $('data-preview').innerHTML = '<h3>Data Preview (first 10 rows)</h3>';
  $('data-preview').appendChild(createTable(preview));

  const cols = Object.keys(trainData[0]);
  const missingList = cols.map((c) => {
    const miss = trainData.reduce((acc, r) => acc + ((r[c] === null || r[c] === undefined || r[c] === '') ? 1 : 0), 0);
    return { col: c, pct: (100 * miss / trainData.length).toFixed(2) };
  });

  $('data-stats').innerHTML =
    `<p>Dataset shape: ${trainData.length} rows × ${cols.length} columns</p>` +
    `<h4>Missing Values (%)</h4>` +
    `<ul>${missingList.map(m => `<li>${m.col}: ${m.pct}%</li>`).join('')}</ul>`;

  // --- inside inspectData(), replace the two chart blocks ---

  // Survival by Sex
  const bySex = {};
  trainData.forEach(row => {
    if (row.Sex != null && row[TARGET] != null) {
      if (!bySex[row.Sex]) bySex[row.Sex] = { survived: 0, total: 0 };
      bySex[row.Sex].total++;
      if (row[TARGET] === 1) bySex[row.Sex].survived++;
    }
  });

  const sexSeries = Object.entries(bySex)
    .map(([sex, s]) => {
      const rate = s.total ? (100 * s.survived / s.total) : NaN;
      return { index: sex, value: rate };
    })
    .filter(d => Number.isFinite(d.value)); // guard against NaN

  await tfvis.render.barchart(
    { name: 'Survival Rate by Sex', tab: 'Charts' },
    sexSeries,
    { xLabel: 'Sex', yLabel: 'Survival Rate (%)' }
  );

  // Survival by Pclass
  const byPclass = {};
  trainData.forEach(row => {
    if (row.Pclass != null && row[TARGET] != null) {
      if (!byPclass[row.Pclass]) byPclass[row.Pclass] = { survived: 0, total: 0 };
      byPclass[row.Pclass].total++;
      if (row[TARGET] === 1) byPclass[row.Pclass].survived++;
    }
  });

  const pclassSeries = Object.entries(byPclass)
    .map(([pc, s]) => {
      const rate = s.total ? (100 * s.survived / s.total) : NaN;
      return { index: `Class ${pc}`, value: rate };
    })
    .filter(d => Number.isFinite(d.value));

  await tfvis.render.barchart(
    { name: 'Survival Rate by Passenger Class', tab: 'Charts' },
    pclassSeries,
    { xLabel: 'Passenger Class', yLabel: 'Survival Rate (%)' }
  );

  $('preprocess-btn').disabled = false;
}

// ======= 3) Preprocess =======
function preprocessData() {
  if (!trainData || !testData) return alert('Load data first.');

  $('preprocessing-output').textContent = 'Preprocessing...';

  // Compute stats on train
  const ages = trainData.map(r => r.Age);
  const fares = trainData.map(r => r.Fare);
  const embarkedVals = trainData.map(r => r.Embarked);

  const ageMed = median(ages);
  const fareMed = median(fares);
  const embarkedMode = mode(embarkedVals);

  const ageStats = meanStd(ages.map(v => (v == null ? ageMed : v)));
  const fareStats = meanStd(fares.map(v => (v == null ? fareMed : v)));

  const addFamily = $('add-family-features').checked;

  // Build X/y for train
  const X = [];
  const y = [];
  trainData.forEach((r) => {
    const vec = rowToFeatures(r, { ageMed, fareMed, embarkedMode, ageStats, fareStats, addFamily });
    if (r[TARGET] == null) return;
    X.push(vec);
    y.push(r[TARGET]);
  });

  preprocessedTrain = {
    X: tf.tensor2d(X),
    y: tf.tensor1d(y, 'float32'),
    stats: { ageMed, fareMed, embarkedMode, ageStats, fareStats, addFamily }
  };

  // Preprocess test (keep as JS arrays for easy export later)
  const testX = [];
  const testIds = [];
  testData.forEach((r) => {
    const vec = rowToFeatures(r, preprocessedTrain.stats);
    testX.push(vec);
    testIds.push(r[ID_COL]);
  });
  preprocessedTest = { X: testX, ids: testIds };

  $('preprocessing-output').innerHTML =
    `<p>Done.</p>
     <p>Train features shape: [${preprocessedTrain.X.shape[0]}, ${preprocessedTrain.X.shape[1]}]</p>
     <p>Train labels shape: [${preprocessedTrain.y.shape[0]}]</p>
     <p>Test features shape: [${preprocessedTest.X.length}, ${preprocessedTest.X[0]?.length || 0}]</p>`;

  $('create-model-btn').disabled = false;
}

function rowToFeatures(r, cfg) {
  const { ageMed, fareMed, embarkedMode, ageStats, fareStats, addFamily } = cfg;

  const age = (r.Age == null) ? ageMed : r.Age;
  const fare = (r.Fare == null) ? fareMed : r.Fare;
  const embarked = (r.Embarked == null) ? embarkedMode : r.Embarked;

  // standardize
  const ageStd = (age - ageStats.mean) / (ageStats.std || 1);
  const fareStd = (fare - fareStats.mean) / (fareStats.std || 1);

  let features = [
    ageStd,
    fareStd,
    (r.SibSp == null ? 0 : r.SibSp),
    (r.Parch == null ? 0 : r.Parch),
    ...oneHot(r.Pclass, CATS.Pclass),
    ...oneHot(r.Sex, CATS.Sex),
    ...oneHot(embarked, CATS.Embarked),
  ];

  if (addFamily) {
    const familySize = (r.SibSp || 0) + (r.Parch || 0) + 1;
    const isAlone = familySize === 1 ? 1 : 0;
    features.push(familySize, isAlone);
  }

  return features;
}

// ======= 4) Model =======
function createModel() {
  if (!preprocessedTrain) return alert('Preprocess first.');
  const inputShape = preprocessedTrain.X.shape[1];

  model = tf.sequential();
  model.add(tf.layers.dense({ units: 16, activation: 'relu', inputShape: [inputShape] }));
  model.add(tf.layers.dense({ units: 1, activation: 'sigmoid' }));

  model.compile({ optimizer: 'adam', loss: 'binaryCrossentropy', metrics: ['accuracy'] });

  const summaryDiv = $('model-summary');
  summaryDiv.innerHTML = '<h3>Model Summary</h3>';
  let s = '<ul>';
  model.layers.forEach((layer, i) => {
    s += `<li>Layer ${i + 1}: ${layer.getClassName()} — Output: ${JSON.stringify(layer.outputShape)}</li>`;
  });
  s += `</ul><p>Total parameters: ${model.countParams()}</p>`;
  summaryDiv.innerHTML += s;

  $('train-btn').disabled = false;
}

// ======= 5) Training (stratified) =======
async function trainModel() {
  if (!model || !preprocessedTrain) return alert('Create model first.');

  $('training-status').textContent = 'Training...';

  // Stratified split
  const X = preprocessedTrain.X.arraySync();
  const y = preprocessedTrain.y.arraySync();
  const idx0 = [], idx1 = [];
  y.forEach((val, i) => (val === 1 ? idx1 : idx0).push(i));
  shuffle(idx0); shuffle(idx1);

  const splitIdx0 = Math.floor(idx0.length * 0.8);
  const splitIdx1 = Math.floor(idx1.length * 0.8);
  const trainIdx = idx0.slice(0, splitIdx0).concat(idx1.slice(0, splitIdx1));
  const valIdx = idx0.slice(splitIdx0).concat(idx1.slice(splitIdx1));
  shuffle(trainIdx); shuffle(valIdx);

  const Xtrain = tf.tensor2d(trainIdx.map(i => X[i]));
  const ytrain = tf.tensor1d(trainIdx.map(i => y[i]), 'float32');
  const Xval = tf.tensor2d(valIdx.map(i => X[i]));
  const yval = tf.tensor1d(valIdx.map(i => y[i]), 'float32');

  // tfjs-vis callbacks
  const visCbs = tfvis.show.fitCallbacks(
    { name: 'Training Performance', tab: 'Charts' },
    ['loss', 'val_loss', 'acc', 'val_acc'],
    { callbacks: ['onEpochEnd'] }
  );

  // Early stopping (manual keep of best weights)
  let bestValLoss = Number.POSITIVE_INFINITY;
  bestWeights = null;

  await model.fit(Xtrain, ytrain, {
    epochs: 50,
    batchSize: 32,
    validationData: [Xval, yval],
    callbacks: {
      onEpochEnd: async (epoch, logs) => {
        const acc = logs.acc ?? logs.accuracy ?? 0;
        const valAcc = logs.val_acc ?? logs.val_accuracy ?? 0;
        $('training-status').textContent =
          `Epoch ${epoch + 1}/50 — loss: ${logs.loss.toFixed(4)} | acc: ${acc.toFixed(4)} | ` +
          `val_loss: ${logs.val_loss.toFixed(4)} | val_acc: ${valAcc.toFixed(4)}`;

        await visCbs.onEpochEnd(epoch, logs);

        if (logs.val_loss < bestValLoss - 1e-6) {
          bestValLoss = logs.val_loss;
          // save weights to memory
          bestWeights = await model.getWeights().map(w => w.clone());
        } else if (epoch >= 5 && logs.val_loss > bestValLoss) {
          // patience hint (not enforced)
        }
      }
    }
  });

  // Restore best weights if captured
  if (bestWeights) model.setWeights(bestWeights);

  $('training-status').innerHTML += '<p>Training completed.</p>';

  // Keep validation data predictions for metrics
  const probsTensor = model.predict(Xval); // shape [n,1]
  valProbs = Array.from(probsTensor.dataSync()); // flatten to 1D
  valLabels = Array.from(yval.dataSync());

  $('threshold-slider').disabled = false;
  $('predict-btn').disabled = false;

  // Initial metrics + ROC
  updateMetrics();
  plotROC(valLabels, valProbs);
}

// ======= 6) Metrics & ROC =======
function updateMetrics() {
  const thr = parseFloat($('threshold-slider').value);

  let tp = 0, tn = 0, fp = 0, fn = 0;
  for (let i = 0; i < valProbs.length; i++) {
    const pred = valProbs[i] >= thr ? 1 : 0;
    const actual = valLabels[i];
    if (pred === 1 && actual === 1) tp++;
    else if (pred === 0 && actual === 0) tn++;
    else if (pred === 1 && actual === 0) fp++;
    else if (pred === 0 && actual === 1) fn++;
  }

  $('confusion-matrix').innerHTML = `
    <table>
      <tr><th></th><th>Predicted Positive</th><th>Predicted Negative</th></tr>
      <tr><th>Actual Positive</th><td>${tp}</td><td>${fn}</td></tr>
      <tr><th>Actual Negative</th><td>${fp}</td><td>${tn}</td></tr>
    </table>
  `;

  const precision = tp / (tp + fp || 1);
  const recall = tp / (tp + fn || 1);
  const f1 = 2 * precision * recall / (precision + recall || 1);
  const accuracy = (tp + tn) / (tp + tn + fp + fn || 1);

  $('performance-metrics').innerHTML = `
    <p>Accuracy: ${(accuracy * 100).toFixed(2)}%</p>
    <p>Precision: ${precision.toFixed(4)}</p>
    <p>Recall: ${recall.toFixed(4)}</p>
    <p>F1 Score: ${f1.toFixed(4)}</p>
  `;
}

function plotROC(yTrue, probs) {
  const thresholds = Array.from({ length: 101 }, (_, i) => i / 100);
  const points = thresholds.map(t => {
    let tp = 0, fp = 0, tn = 0, fn = 0;
    for (let i = 0; i < probs.length; i++) {
      const p = probs[i] >= t ? 1 : 0;
      const y = yTrue[i];
      if (y === 1) (p === 1 ? tp++ : fn++);
      else (p === 1 ? fp++ : tn++);
    }
    const tpr = tp / (tp + fn || 1);
    const fpr = fp / (fp + tn || 1);
    return { x: fpr, y: tpr };
  }).sort((a, b) => a.x - b.x);

  // AUC (trapezoidal)
  let auc = 0;
  for (let i = 1; i < points.length; i++) {
    const dx = points[i].x - points[i - 1].x;
    const avgY = (points[i].y + points[i - 1].y) / 2;
    auc += dx * avgY;
  }

  tfvis.render.linechart(
    { name: 'ROC Curve', tab: 'Evaluation' },
    { values: points, series: ['ROC'] },
    { xLabel: 'False Positive Rate', yLabel: 'True Positive Rate', width: 420, height: 420 }
  );

  // Append AUC
  const metricsDiv = $('performance-metrics');
  metricsDiv.innerHTML += `<p>AUC: ${auc.toFixed(4)}</p>`;
}

// ======= 7) Predict on test =======
async function predictOnTest() {
  if (!model || !preprocessedTest) return alert('Train model first.');
  $('prediction-output').textContent = 'Predicting...';

  const Xtest = tf.tensor2d(preprocessedTest.X);
  const preds = model.predict(Xtest); // [n,1]
  const probs = Array.from(preds.dataSync());

  const results = preprocessedTest.ids.map((id, i) => ({
    PassengerId: id,
    Survived: probs[i] >= 0.5 ? 1 : 0,
    Probability: probs[i]
  }));

  // Render first 10
  const head = results.slice(0, 10);
  const table = document.createElement('table');
  const header = document.createElement('tr');
  ['PassengerId', 'Survived', 'Probability'].forEach(h => {
    const th = document.createElement('th'); th.textContent = h; header.appendChild(th);
  });
  table.appendChild(header);
  head.forEach(r => {
    const tr = document.createElement('tr');
    const cells = [r.PassengerId, r.Survived, r.Probability.toFixed(4)];
    cells.forEach(v => { const td = document.createElement('td'); td.textContent = v; tr.appendChild(td); });
    table.appendChild(tr);
  });

  $('prediction-output').innerHTML = '<h3>Prediction Results (first 10)</h3>';
  $('prediction-output').appendChild(table);
  $('prediction-output').innerHTML += `<p>Total predictions: ${results.length}</p>`;

  // Keep for export
  window.__testProbs = probs;
  $('export-btn').disabled = true; // will enable below if IDs present
  if (preprocessedTest.ids.every(id => id != null)) $('export-btn').disabled = false;
}

// ======= 8) Export =======
async function exportResults() {
  if (!window.__testProbs || !preprocessedTest) return alert('Run prediction first.');
  $('export-status').textContent = 'Exporting...';

  const probs = window.__testProbs;
  let subCSV = 'PassengerId,Survived\n';
  let proCSV = 'PassengerId,Probability\n';
  preprocessedTest.ids.forEach((id, i) => {
    const p = probs[i];
    subCSV += `${id},${p >= 0.5 ? 1 : 0}\n`;
    proCSV += `${id},${p.toFixed(6)}\n`;
  });

  const download = (name, text) => {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([text], { type: 'text/csv' }));
    a.download = name;
    a.click();
  };
  download('submission.csv', subCSV);
  download('probabilities.csv', proCSV);

  try {
    await model.save('downloads://titanic-tfjs-model');
    $('export-status').innerHTML = `
      <p>Export completed!</p>
      <p>Downloaded: submission.csv</p>
      <p>Downloaded: probabilities.csv</p>
      <p>Model saved to browser downloads</p>
    `;
  } catch (e) {
    $('export-status').textContent = `Export finished (model save failed): ${e.message}`;
  }
}
