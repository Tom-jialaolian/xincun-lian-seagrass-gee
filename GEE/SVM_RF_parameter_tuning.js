// SVM and RF parameter tuning

// Input Asset must contain class, stable_random and all seven model-band properties.
// Use the same _Samples Asset in modules 03-05 to preserve the sample split.
var samplesAsset = 'projects/your-project/assets/your_scene_Samples';

var modelBands = ['B1', 'B2', 'B3', 'B4', 'B5', 'B8', 'B8A'];
var randomSeed = 42;
// Sample split settings.
var originTestRatio = 0.2;
var kFolds = 5;

var exportFolder = 'GEE_Tuning_Results';
var exportFileName = 'SVM_RF_parameter_tuning_results';

// Build the CV sample set and folds
var allSamples = ee.FeatureCollection(samplesAsset);

allSamples = allSamples.filter(
  ee.Filter.notNull(['class', 'stable_random'].concat(modelBands))
);

var seagrassSamples = allSamples.filter(ee.Filter.eq('class', 0));
var odwSamples = allSamples.filter(ee.Filter.eq('class', 1));
var sandSamples = allSamples.filter(ee.Filter.eq('class', 2));

function makeCvSet(classSamples) {
  var sorted = classSamples.sort('stable_random');
  var n = sorted.size();
  var testCount = ee.Number(originTestRatio).multiply(n).round();
  var cvCount = n.subtract(testCount);
  var cvList = sorted.toList(n).slice(testCount, n);

  return ee.FeatureCollection(
    ee.List.sequence(0, cvCount.subtract(1)).map(function(index) {
      index = ee.Number(index);
      return ee.Feature(cvList.get(index)).set({
        split: 'CV',
        fold: index.mod(kFolds).add(1).int()
      });
    })
  );
}

var cvSet = ee.FeatureCollection([
  makeCvSet(seagrassSamples),
  makeCvSet(odwSamples),
  makeCvSet(sandSamples)
]).flatten();

var foldTrainSets = [];
var foldValidSets = [];
for (var foldIndex = 1; foldIndex <= kFolds; foldIndex++) {
  foldTrainSets.push(cvSet.filter(ee.Filter.neq('fold', foldIndex)));
  foldValidSets.push(cvSet.filter(ee.Filter.eq('fold', foldIndex)));
}

function safeDivide(numerator, denominator) {
  numerator = ee.Number(numerator);
  denominator = ee.Number(denominator);
  return ee.Number(ee.Algorithms.If(denominator.neq(0), numerator.divide(denominator), 0));
}

function tuningMetrics(cm) {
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
    oa: cm.accuracy(),
    sg_f1: sgF1,
    odw_f1: odwF1,
    sand_f1: sandF1,
    macro_f1: sgF1.add(odwF1).add(sandF1).divide(3)
  });
}

function rankKey(f1Mean, f1SD, oaMean, oaSD, paramIndex) {
  // Fixed-width lexicographic ranking, with 12 decimal places for the first four terms.
  return ee.Number(1).subtract(f1Mean).format('%016.12f')
    .cat('_').cat(ee.Number(f1SD).format('%016.12f'))
    .cat('_').cat(ee.Number(1).subtract(oaMean).format('%016.12f'))
    .cat('_').cat(ee.Number(oaSD).format('%016.12f'))
    .cat('_').cat(ee.Number(paramIndex).format('%04d'));
}

var gammaValues = [0.001, 0.01, 0.1, 1, 10, 100, 1000];
var costValues = [0.01, 0.1, 1, 10, 100, 1000, 10000];

function evaluateSVM(gamma, cost, gammaIndex, costIndex, paramIndex) {
  var foldOA = [];
  var foldSGF1 = [];
  var foldODWF1 = [];
  var foldSandF1 = [];
  var foldMacroF1 = [];

  for (var fold = 0; fold < kFolds; fold++) {
    var classifier = ee.Classifier.libsvm({
      decisionProcedure: 'Voting', svmType: 'C_SVC', kernelType: 'RBF',
      shrinking: true, gamma: gamma, cost: cost
    }).train({
      features: foldTrainSets[fold], classProperty: 'class', inputProperties: modelBands
    });
    var cm = foldValidSets[fold].classify(classifier)
      .errorMatrix('class', 'classification', [0, 1, 2]);
    var metrics = tuningMetrics(cm);
    foldOA.push(ee.Number(metrics.get('oa')));
    foldSGF1.push(ee.Number(metrics.get('sg_f1')));
    foldODWF1.push(ee.Number(metrics.get('odw_f1')));
    foldSandF1.push(ee.Number(metrics.get('sand_f1')));
    foldMacroF1.push(ee.Number(metrics.get('macro_f1')));
  }

  var oaMean = ee.Number(ee.List(foldOA).reduce(ee.Reducer.mean()));
  var oaSD = ee.Number(ee.List(foldOA).reduce(ee.Reducer.stdDev()));
  var sgF1Mean = ee.Number(ee.List(foldSGF1).reduce(ee.Reducer.mean()));
  var sgF1SD = ee.Number(ee.List(foldSGF1).reduce(ee.Reducer.stdDev()));
  var odwF1Mean = ee.Number(ee.List(foldODWF1).reduce(ee.Reducer.mean()));
  var odwF1SD = ee.Number(ee.List(foldODWF1).reduce(ee.Reducer.stdDev()));
  var sandF1Mean = ee.Number(ee.List(foldSandF1).reduce(ee.Reducer.mean()));
  var sandF1SD = ee.Number(ee.List(foldSandF1).reduce(ee.Reducer.stdDev()));
  var macroF1Mean = ee.Number(ee.List(foldMacroF1).reduce(ee.Reducer.mean()));
  var macroF1SD = ee.Number(ee.List(foldMacroF1).reduce(ee.Reducer.stdDev()));

  var properties = {
    model: 'SVM', param_index: paramIndex,
    gamma: gamma, cost: cost,
    gamma_index: gammaIndex, cost_index: costIndex,
    cv_oa_mean: oaMean, cv_oa_sd: oaSD,
    cv_sg_f1_mean: sgF1Mean, cv_sg_f1_sd: sgF1SD,
    cv_odw_f1_mean: odwF1Mean, cv_odw_f1_sd: odwF1SD,
    cv_sand_f1_mean: sandF1Mean, cv_sand_f1_sd: sandF1SD,
    cv_macro_f1_mean: macroF1Mean, cv_macro_f1_sd: macroF1SD,
    rank_key: rankKey(sgF1Mean, sgF1SD, oaMean, oaSD, paramIndex)
  };

  for (var foldOut = 0; foldOut < kFolds; foldOut++) {
    var foldNo = foldOut + 1;
    properties['fold' + foldNo + '_oa'] = foldOA[foldOut];
    properties['fold' + foldNo + '_sg_f1'] = foldSGF1[foldOut];
    properties['fold' + foldNo + '_odw_f1'] = foldODWF1[foldOut];
    properties['fold' + foldNo + '_sand_f1'] = foldSandF1[foldOut];
    properties['fold' + foldNo + '_macro_f1'] = foldMacroF1[foldOut];
  }

  return ee.Feature(null, properties);
}

var svmFeatures = [];
var svmParamIndex = 0;
for (var gi = 0; gi < gammaValues.length; gi++) {
  for (var ci = 0; ci < costValues.length; ci++) {
    svmFeatures.push(evaluateSVM(
      gammaValues[gi], costValues[ci], gi, ci, svmParamIndex
    ));
    svmParamIndex++;
  }
}
var svmGrid = ee.FeatureCollection(svmFeatures);
var bestSVM = ee.Feature(svmGrid.sort('rank_key', true).first());
var bestSVMIndex = ee.Number(bestSVM.get('param_index'));

var rfTrees = 500;
var variablesPerSplitValues = [1, 2, 3, 4, 5, 6, 7];
var minLeafValues = [1, 2, 5, 10];
var bagFractionValues = [0.5, 0.7, 0.9];

function makeRF(variablesPerSplit, minLeaf, bagFraction) {
  return ee.Classifier.smileRandomForest(
    rfTrees, variablesPerSplit, minLeaf, bagFraction, null, randomSeed
  );
}

function evaluateRF(vps, minLeaf, bagFraction, vpsIndex, leafIndex, bagIndex, paramIndex) {
  var foldOA = [];
  var foldSGF1 = [];
  var foldODWF1 = [];
  var foldSandF1 = [];
  var foldMacroF1 = [];

  for (var fold = 0; fold < kFolds; fold++) {
    var classifier = makeRF(vps, minLeaf, bagFraction).train({
      features: foldTrainSets[fold], classProperty: 'class', inputProperties: modelBands
    });
    var cm = foldValidSets[fold].classify(classifier)
      .errorMatrix('class', 'classification', [0, 1, 2]);
    var metrics = tuningMetrics(cm);
    foldOA.push(ee.Number(metrics.get('oa')));
    foldSGF1.push(ee.Number(metrics.get('sg_f1')));
    foldODWF1.push(ee.Number(metrics.get('odw_f1')));
    foldSandF1.push(ee.Number(metrics.get('sand_f1')));
    foldMacroF1.push(ee.Number(metrics.get('macro_f1')));
  }

  var oaMean = ee.Number(ee.List(foldOA).reduce(ee.Reducer.mean()));
  var oaSD = ee.Number(ee.List(foldOA).reduce(ee.Reducer.stdDev()));
  var sgF1Mean = ee.Number(ee.List(foldSGF1).reduce(ee.Reducer.mean()));
  var sgF1SD = ee.Number(ee.List(foldSGF1).reduce(ee.Reducer.stdDev()));
  var odwF1Mean = ee.Number(ee.List(foldODWF1).reduce(ee.Reducer.mean()));
  var odwF1SD = ee.Number(ee.List(foldODWF1).reduce(ee.Reducer.stdDev()));
  var sandF1Mean = ee.Number(ee.List(foldSandF1).reduce(ee.Reducer.mean()));
  var sandF1SD = ee.Number(ee.List(foldSandF1).reduce(ee.Reducer.stdDev()));
  var macroF1Mean = ee.Number(ee.List(foldMacroF1).reduce(ee.Reducer.mean()));
  var macroF1SD = ee.Number(ee.List(foldMacroF1).reduce(ee.Reducer.stdDev()));

  var properties = {
    model: 'RF', param_index: paramIndex,
    trees: rfTrees, variables_per_split: vps,
    min_leaf: minLeaf, bag_fraction: bagFraction,
    vps_index: vpsIndex, leaf_index: leafIndex, bag_index: bagIndex,
    cv_oa_mean: oaMean, cv_oa_sd: oaSD,
    cv_sg_f1_mean: sgF1Mean, cv_sg_f1_sd: sgF1SD,
    cv_odw_f1_mean: odwF1Mean, cv_odw_f1_sd: odwF1SD,
    cv_sand_f1_mean: sandF1Mean, cv_sand_f1_sd: sandF1SD,
    cv_macro_f1_mean: macroF1Mean, cv_macro_f1_sd: macroF1SD,
    rank_key: rankKey(sgF1Mean, sgF1SD, oaMean, oaSD, paramIndex)
  };

  for (var foldOut = 0; foldOut < kFolds; foldOut++) {
    var foldNo = foldOut + 1;
    properties['fold' + foldNo + '_oa'] = foldOA[foldOut];
    properties['fold' + foldNo + '_sg_f1'] = foldSGF1[foldOut];
    properties['fold' + foldNo + '_odw_f1'] = foldODWF1[foldOut];
    properties['fold' + foldNo + '_sand_f1'] = foldSandF1[foldOut];
    properties['fold' + foldNo + '_macro_f1'] = foldMacroF1[foldOut];
  }

  return ee.Feature(null, properties);
}

var rfFeatures = [];
var rfParamIndex = 0;
for (var vi = 0; vi < variablesPerSplitValues.length; vi++) {
  for (var li = 0; li < minLeafValues.length; li++) {
    for (var bi = 0; bi < bagFractionValues.length; bi++) {
      rfFeatures.push(evaluateRF(
        variablesPerSplitValues[vi], minLeafValues[li], bagFractionValues[bi],
        vi, li, bi, rfParamIndex
      ));
      rfParamIndex++;
    }
  }
}
var rfGrid = ee.FeatureCollection(rfFeatures);
var bestRF = ee.Feature(rfGrid.sort('rank_key', true).first());
var bestRFIndex = ee.Number(bestRF.get('param_index'));

// Export results
var svmGridRows = svmGrid.map(function(feature) {
  feature = ee.Feature(feature);
  return feature.set(
    'is_best',
    ee.Number(feature.get('param_index')).eq(bestSVMIndex).int()
  );
});

var rfGridRows = rfGrid.map(function(feature) {
  feature = ee.Feature(feature);
  return feature.set(
    'is_best',
    ee.Number(feature.get('param_index')).eq(bestRFIndex).int()
  );
});

var tuningResults = svmGridRows.merge(rfGridRows);

var tuningSelectors = [
  'model', 'param_index',
  'gamma', 'cost', 'gamma_index', 'cost_index',
  'trees', 'variables_per_split', 'min_leaf', 'bag_fraction',
  'vps_index', 'leaf_index', 'bag_index',
  'cv_oa_mean', 'cv_oa_sd',
  'cv_sg_f1_mean', 'cv_sg_f1_sd',
  'cv_odw_f1_mean', 'cv_odw_f1_sd',
  'cv_sand_f1_mean', 'cv_sand_f1_sd',
  'cv_macro_f1_mean', 'cv_macro_f1_sd',
  'rank_key', 'is_best',
  'fold1_oa', 'fold1_sg_f1', 'fold1_odw_f1', 'fold1_sand_f1', 'fold1_macro_f1',
  'fold2_oa', 'fold2_sg_f1', 'fold2_odw_f1', 'fold2_sand_f1', 'fold2_macro_f1',
  'fold3_oa', 'fold3_sg_f1', 'fold3_odw_f1', 'fold3_sand_f1', 'fold3_macro_f1',
  'fold4_oa', 'fold4_sg_f1', 'fold4_odw_f1', 'fold4_sand_f1', 'fold4_macro_f1',
  'fold5_oa', 'fold5_sg_f1', 'fold5_odw_f1', 'fold5_sand_f1', 'fold5_macro_f1'
];

print('Best SVM parameter combination', bestSVM);
print('Best RF parameter combination', bestRF);

Export.table.toDrive({
  collection: tuningResults,
  description: exportFileName,
  folder: exportFolder,
  fileNamePrefix: exportFileName,
  fileFormat: 'CSV',
  selectors: tuningSelectors
});
