// SVM and RF accuracy assessment on the reserved Origin-test set

// Use the same _Samples Asset as modules 03 and 04.
var samplesAsset = 'projects/your-project/assets/your_scene_Samples';

var modelBands = ['B1', 'B2', 'B3', 'B4', 'B5', 'B8', 'B8A'];
var randomSeed = 42;
var originTestRatio = 0.2;
var kFolds = 5;

// Enter the same five tuned values used in module 04.
var bestParameters = {
  svm: {
    gamma: null,
    cost: null
  },
  rf: {
    variablesPerSplit: null,
    minLeaf: null,
    bagFraction: null
  }
};

var exportFolder = 'GEE_Classification_Results';
var exportPrefix = 'seagrass_classification';

var bestGamma = bestParameters.svm.gamma;
var bestCost = bestParameters.svm.cost;
var rfTrees = 500;
var bestVariablesPerSplit = bestParameters.rf.variablesPerSplit;
var bestLeaf = bestParameters.rf.minLeaf;
var bestBag = bestParameters.rf.bagFraction;

if (
  bestParameters.svm.gamma === null ||
  bestParameters.svm.cost === null ||
  bestParameters.rf.variablesPerSplit === null ||
  bestParameters.rf.minLeaf === null ||
  bestParameters.rf.bagFraction === null
) {
  throw new Error('Enter the tuned SVM and RF parameter values from the parameter-tuning results.');
}

// Inputs and sample split
var validSamples = ee.FeatureCollection(samplesAsset);
validSamples = validSamples.filter(
  ee.Filter.notNull(['class', 'stable_random'].concat(modelBands))
);

var seagrassSamples = validSamples.filter(ee.Filter.eq('class', 0));
var odwSamples = validSamples.filter(ee.Filter.eq('class', 1));
var sandSamples = validSamples.filter(ee.Filter.eq('class', 2));

function splitClass(classSamples) {
  var sorted = classSamples.sort('stable_random');
  var n = sorted.size();
  var testCount = ee.Number(originTestRatio).multiply(n).round();
  var cvCount = n.subtract(testCount);
  var allList = sorted.toList(n);
  var classOriginTest = ee.FeatureCollection(allList.slice(0, testCount)).map(function(feature) {
    return ee.Feature(feature).set({split: 'ORIGIN_TEST', fold: 0});
  });
  var cvList = allList.slice(testCount, n);
  var classCV = ee.FeatureCollection(
    ee.List.sequence(0, cvCount.subtract(1)).map(function(index) {
      index = ee.Number(index);
      return ee.Feature(cvList.get(index)).set({
        split: 'CV',
        fold: index.mod(kFolds).add(1).int()
      });
    })
  );
  return {cvSet: classCV, originTestSet: classOriginTest};
}

var sgSplit = splitClass(seagrassSamples);
var odwSplit = splitClass(odwSamples);
var sandSplit = splitClass(sandSamples);
var allSamples = ee.FeatureCollection([
  sgSplit.cvSet, odwSplit.cvSet, sandSplit.cvSet,
  sgSplit.originTestSet, odwSplit.originTestSet, sandSplit.originTestSet
]).flatten();
var cvSet = allSamples.filter(ee.Filter.eq('split', 'CV'));
var originTestSet = allSamples.filter(ee.Filter.eq('split', 'ORIGIN_TEST'));


// Origin-test accuracy metrics
function safeDivide(numerator, denominator) {
  numerator = ee.Number(numerator);
  denominator = ee.Number(denominator);
  return ee.Number(ee.Algorithms.If(denominator.neq(0), numerator.divide(denominator), 0));
}

function metricsDict(cm) {
  var arr = cm.array();
  var m00 = ee.Number(arr.get([0, 0]));
  var m01 = ee.Number(arr.get([0, 1]));
  var m02 = ee.Number(arr.get([0, 2]));
  var m10 = ee.Number(arr.get([1, 0]));
  var m11 = ee.Number(arr.get([1, 1]));
  var m12 = ee.Number(arr.get([1, 2]));
  var m20 = ee.Number(arr.get([2, 0]));
  var m21 = ee.Number(arr.get([2, 1]));
  var m22 = ee.Number(arr.get([2, 2]));
  var row0 = m00.add(m01).add(m02);
  var row1 = m10.add(m11).add(m12);
  var row2 = m20.add(m21).add(m22);
  var col0 = m00.add(m10).add(m20);
  var col1 = m01.add(m11).add(m21);
  var col2 = m02.add(m12).add(m22);
  var sgPA = safeDivide(m00, row0);
  var sgUA = safeDivide(m00, col0);
  var sgF1 = safeDivide(sgPA.multiply(sgUA).multiply(2), sgPA.add(sgUA));
  var odwPA = safeDivide(m11, row1);
  var odwUA = safeDivide(m11, col1);
  var odwF1 = safeDivide(odwPA.multiply(odwUA).multiply(2), odwPA.add(odwUA));
  var sandPA = safeDivide(m22, row2);
  var sandUA = safeDivide(m22, col2);
  var sandF1 = safeDivide(sandPA.multiply(sandUA).multiply(2), sandPA.add(sandUA));
  return ee.Dictionary({
    test_oa: cm.accuracy(), test_kappa: cm.kappa(),
    test_sg_pa: sgPA, test_sg_ua: sgUA, test_sg_f1: sgF1,
    test_odw_pa: odwPA, test_odw_ua: odwUA, test_odw_f1: odwF1,
    test_sand_pa: sandPA, test_sand_ua: sandUA, test_sand_f1: sandF1,
    test_macro_f1: sgF1.add(odwF1).add(sandF1).divide(3),
    sg_to_odw: safeDivide(m01, row0),
    sg_to_sand: safeDivide(m02, row0),
    odw_to_sg: safeDivide(m10, row1),
    sand_to_sg: safeDivide(m20, row2),
    m00: m00, m01: m01, m02: m02,
    m10: m10, m11: m11, m12: m12,
    m20: m20, m21: m21, m22: m22
  });
}

// Train the final SVM and RF models and predict the Origin-test set.
function makeSVM(outputMode) {
  var classifier = ee.Classifier.libsvm({
    decisionProcedure: 'Voting', svmType: 'C_SVC', kernelType: 'RBF',
    shrinking: true, gamma: bestGamma, cost: bestCost
  });
  return outputMode ? classifier.setOutputMode(outputMode) : classifier;
}

function makeRF(outputMode) {
  var classifier = ee.Classifier.smileRandomForest(
    rfTrees, bestVariablesPerSplit, bestLeaf, bestBag, null, randomSeed
  );
  return outputMode ? classifier.setOutputMode(outputMode) : classifier;
}

// Train class and probability classifiers for Origin-test evaluation.
var svmClassifier = makeSVM(null).train({
  features: cvSet, classProperty: 'class', inputProperties: modelBands
});
var rfClassifier = makeRF(null).train({
  features: cvSet, classProperty: 'class', inputProperties: modelBands
});
var svmProbabilityClassifier = makeSVM('MULTIPROBABILITY').train({
  features: cvSet, classProperty: 'class', inputProperties: modelBands
});
var rfProbabilityClassifier = makeRF('MULTIPROBABILITY').train({
  features: cvSet, classProperty: 'class', inputProperties: modelBands
});

var svmTestCM = originTestSet.classify(svmClassifier)
  .errorMatrix('class', 'classification', [0, 1, 2]);
var svmTestMetrics = metricsDict(svmTestCM);
var rfTestCM = originTestSet.classify(rfClassifier)
  .errorMatrix('class', 'classification', [0, 1, 2]);
var rfTestMetrics = metricsDict(rfTestCM);

var testPredictions = originTestSet
  .classify(svmClassifier, 'svm_pred')
  .classify(svmProbabilityClassifier, 'svm_prob_array')
  .classify(rfClassifier, 'rf_pred')
  .classify(rfProbabilityClassifier, 'rf_prob_array');

// RF variable-importance diagnostics
var rfExplain = ee.Dictionary(rfClassifier.explain());
var rfImportance = ee.Dictionary(rfExplain.get('importance'));
var rfOobError = ee.Number(ee.Algorithms.If(
  rfExplain.contains('outOfBagErrorEstimate'),
  rfExplain.get('outOfBagErrorEstimate'),
  -1
));
function importanceValue(bandName) {
  return ee.Number(ee.Algorithms.If(
    rfImportance.contains(bandName), rfImportance.get(bandName), 0
  ));
}
var impB1 = importanceValue('B1');
var impB2 = importanceValue('B2');
var impB3 = importanceValue('B3');
var impB4 = importanceValue('B4');
var impB5 = importanceValue('B5');
var impB8 = importanceValue('B8');
var impB8A = importanceValue('B8A');
var importanceSum = ee.Number(ee.List([
  impB1, impB2, impB3, impB4, impB5, impB8, impB8A
]).reduce(ee.Reducer.sum()));
function importancePct(value) {
  return safeDivide(value, importanceSum).multiply(100);
}

// Build the Origin-test evaluation table.
// Preserve sample IDs and coordinates; *_pred_export fields use raster codes 1-3.
var testPredictionRows = testPredictions.map(function(feature) {
  feature = ee.Feature(feature);

  var svmProb = ee.Array(feature.get('svm_prob_array')).toList();
  var rfProb = ee.Array(feature.get('rf_prob_array')).toList();
  var trueClass = ee.Number(feature.get('class')).int();
  var svmPred = ee.Number(feature.get('svm_pred')).int();
  var rfPred = ee.Number(feature.get('rf_pred')).int();

  return ee.Feature(null, {
    record_type: 'TEST_PRED',
    record_id: feature.get('sample_id'),
    sample_id: feature.get('sample_id'),
    coord_id: feature.get('coord_id'),
    sample_batch: feature.get('sample_batch'),
    scene_id: feature.get('scene_id'),
    class: trueClass,
    class_label: feature.get('class_label'),
    split: feature.get('split'),
    fold: feature.get('fold'),
    lon: feature.get('sample_lon'),
    lat: feature.get('sample_lat'),
    pixel_lon: feature.get('pixel_lon'),
    pixel_lat: feature.get('pixel_lat'),
    svm_pred_class: svmPred,
    rf_pred_class: rfPred,
    svm_pred_export: svmPred.add(1),
    rf_pred_export: rfPred.add(1),
    svm_correct: svmPred.eq(trueClass).int(),
    rf_correct: rfPred.eq(trueClass).int(),
    model_agree: svmPred.eq(rfPred).int(),
    both_correct: svmPred.eq(trueClass).and(rfPred.eq(trueClass)).int(),
    svm_p_seagrass: ee.Number(svmProb.get(0)),
    svm_p_odw: ee.Number(svmProb.get(1)),
    svm_p_sand: ee.Number(svmProb.get(2)),
    rf_p_seagrass: ee.Number(rfProb.get(0)),
    rf_p_odw: ee.Number(rfProb.get(1)),
    rf_p_sand: ee.Number(rfProb.get(2)),
    probability_unit: '0_1',
    prediction_training_set: 'CV_80pct',
    prediction_evaluation_set: 'class_stratified_holdout_ORIGIN_TEST_20pct',
    prediction_evaluation_scope: 'withheld_from_tuning_and_training_within_scene|not_spatial_independence'
  });
});

var svmResult = ee.Feature(null, svmTestMetrics).set({
  record_type: 'RESULT',
  model: 'SVM',
  gamma: bestGamma,
  cost: bestCost
});

var rfResult = ee.Feature(null, rfTestMetrics).set({
  record_type: 'RESULT',
  model: 'RF',
  trees: rfTrees,
  variables_per_split: bestVariablesPerSplit,
  min_leaf: bestLeaf,
  bag_fraction: bestBag,
  rf_oob_error: rfOobError,
  imp_b1: impB1,
  imp_b2: impB2,
  imp_b3: impB3,
  imp_b4: impB4,
  imp_b5: impB5,
  imp_b8: impB8,
  imp_b8a: impB8A,
  imp_b1_pct: importancePct(impB1),
  imp_b2_pct: importancePct(impB2),
  imp_b3_pct: importancePct(impB3),
  imp_b4_pct: importancePct(impB4),
  imp_b5_pct: importancePct(impB5),
  imp_b8_pct: importancePct(impB8),
  imp_b8a_pct: importancePct(impB8A)
});

var resultTable = ee.FeatureCollection([svmResult, rfResult])
  .merge(testPredictionRows);

var resultSelectors = [
  'record_type', 'record_id', 'model', 'class',
  'sample_id', 'coord_id', 'sample_batch', 'scene_id', 'class_label', 'split', 'fold',
  'lon', 'lat', 'pixel_lon', 'pixel_lat',
  'svm_pred_class', 'rf_pred_class', 'svm_pred_export', 'rf_pred_export',
  'svm_correct', 'rf_correct', 'model_agree', 'both_correct',
  'svm_p_seagrass', 'svm_p_odw', 'svm_p_sand',
  'rf_p_seagrass', 'rf_p_odw', 'rf_p_sand', 'probability_unit',
  'prediction_training_set', 'prediction_evaluation_set', 'prediction_evaluation_scope',
  'test_oa', 'test_kappa',
  'test_sg_pa', 'test_sg_ua', 'test_sg_f1',
  'test_odw_pa', 'test_odw_ua', 'test_odw_f1',
  'test_sand_pa', 'test_sand_ua', 'test_sand_f1',
  'test_macro_f1',
  'sg_to_odw', 'sg_to_sand', 'odw_to_sg', 'sand_to_sg',
  'm00', 'm01', 'm02', 'm10', 'm11', 'm12', 'm20', 'm21', 'm22',
  'gamma', 'cost', 'trees', 'variables_per_split', 'min_leaf', 'bag_fraction',
  'rf_oob_error',
  'imp_b1', 'imp_b2', 'imp_b3', 'imp_b4', 'imp_b5', 'imp_b8', 'imp_b8a',
  'imp_b1_pct', 'imp_b2_pct', 'imp_b3_pct', 'imp_b4_pct',
  'imp_b5_pct', 'imp_b8_pct', 'imp_b8a_pct'
];

print('Origin-test evaluation results', ee.FeatureCollection([svmResult, rfResult]));
print('RF variable importance (%)', ee.Dictionary({
  B1: importancePct(impB1),
  B2: importancePct(impB2),
  B3: importancePct(impB3),
  B4: importancePct(impB4),
  B5: importancePct(impB5),
  B8: importancePct(impB8),
  B8A: importancePct(impB8A)
}));

// Export accuracy-assessment results
Export.table.toDrive({
  collection: resultTable,
  description: exportPrefix + '_Evaluation',
  fileNamePrefix: exportPrefix + '_Evaluation',
  folder: exportFolder,
  fileFormat: 'CSV',
  selectors: resultSelectors
});
