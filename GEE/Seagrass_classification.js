// Seagrass classification with SVM and RF

// Use the matching _Samples Asset, _ModelComposite Asset and ROI.
var samplesAsset = 'projects/your-project/assets/your_scene_Samples';
var modelCompositeAsset = 'projects/your-project/assets/your_scene_ModelComposite';
var roiAsset = 'projects/your-project/assets/your_study_area';

var modelBands = ['B1', 'B2', 'B3', 'B4', 'B5', 'B8', 'B8A'];
var randomSeed = 42;
// Sample split settings.
var originTestRatio = 0.2;
var kFolds = 5;

// Enter the five tuned values from the two is_best = 1 rows in module 03's CSV.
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

// Use the exact B2 CRS and affine transform stored in the model image Asset.
var referenceProjection = ee.Image(modelCompositeAsset).select('B2').projection();
var referenceGrid = referenceProjection.getInfo();

var noDataValue = 65535;

var bestGamma = bestParameters.svm.gamma;
var bestCost = bestParameters.svm.cost;
var rfTrees = 500;
var bestVariablesPerSplit = bestParameters.rf.variablesPerSplit;
var bestLeaf = bestParameters.rf.minLeaf;
var bestBag = bestParameters.rf.bagFraction;

// Inputs and sample split
if (
  bestParameters.svm.gamma === null ||
  bestParameters.svm.cost === null ||
  bestParameters.rf.variablesPerSplit === null ||
  bestParameters.rf.minLeaf === null ||
  bestParameters.rf.bagFraction === null
) {
  throw new Error('Enter the tuned SVM and RF parameter values from the parameter-tuning results.');
}

var validSamples = ee.FeatureCollection(samplesAsset);
var modelComposite = ee.Image(modelCompositeAsset).select(modelBands)
  .setDefaultProjection(referenceProjection);
var region = ee.FeatureCollection(roiAsset).geometry();
var exportRegion = region.bounds(1);

validSamples = validSamples.filter(
  ee.Filter.notNull(['class', 'stable_random'].concat(modelBands))
);

var seagrassSamples = validSamples.filter(ee.Filter.eq('class', 0));
var odwSamples = validSamples.filter(ee.Filter.eq('class', 1));
var sandSamples = validSamples.filter(ee.Filter.eq('class', 2));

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

// Final model training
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

// Apply the trained models to the input image.
var svmClass = modelComposite.classify(svmClassifier);
var svmProbability = modelComposite.classify(svmProbabilityClassifier)
  .arrayFlatten([['SVM_P_Seagrass', 'SVM_P_ODW', 'SVM_P_Sand']]);
var rfClass = modelComposite.classify(rfClassifier);
var rfProbability = modelComposite.classify(rfProbabilityClassifier)
  .arrayFlatten([['RF_P_Seagrass', 'RF_P_ODW', 'RF_P_Sand']]);

// Prepare the eight-band classification output
var noDataCanvas = ee.Image.constant(noDataValue).uint16();

var roiMask01 = ee.Image.constant(1).clip(region)
  .unmask(0, false).gt(0);

var modelValidMask = modelComposite.mask().reduce(ee.Reducer.min())
  .rename('ValidMask').setDefaultProjection(referenceProjection);
var modelValidMask01 = modelValidMask.unmask(0, false).gt(0)
  .and(roiMask01);

var rfClassEncoded = rfClass.remap([0, 1, 2], [1, 2, 3], 0)
  .unmask(0, false).uint16();
var svmClassEncoded = svmClass.remap([0, 1, 2], [1, 2, 3], 0)
  .unmask(0, false).uint16();

var rfOutput = noDataCanvas.where(modelValidMask01, rfClassEncoded)
  .rename('RF_Class');
var svmOutput = noDataCanvas.where(modelValidMask01, svmClassEncoded)
  .rename('SVM_Class');

var rfProbabilityNames = ['RF_P_Seagrass', 'RF_P_ODW', 'RF_P_Sand'];
var svmProbabilityNames = ['SVM_P_Seagrass', 'SVM_P_ODW', 'SVM_P_Sand'];

var rfProbabilityNoDataCanvas = ee.Image.constant(
  [noDataValue, noDataValue, noDataValue]
).rename(rfProbabilityNames).uint16();

var svmProbabilityNoDataCanvas = ee.Image.constant(
  [noDataValue, noDataValue, noDataValue]
).rename(svmProbabilityNames).uint16();

var rfProbabilityEncoded = rfProbability.multiply(10000)
  .round().clamp(0, 10000).unmask(0, false)
  .uint16().rename(rfProbabilityNames);

var svmProbabilityEncoded = svmProbability.multiply(10000)
  .round().clamp(0, 10000).unmask(0, false)
  .uint16().rename(svmProbabilityNames);

var rfProbabilityOutput = rfProbabilityNoDataCanvas
  .where(modelValidMask01, rfProbabilityEncoded);

var svmProbabilityOutput = svmProbabilityNoDataCanvas
  .where(modelValidMask01, svmProbabilityEncoded);

var classificationOutput = rfOutput
  .addBands(svmOutput)
  .addBands(rfProbabilityOutput)
  .addBands(svmProbabilityOutput)
  .setDefaultProjection(referenceProjection);

// Export the classification raster on the model image's reference grid.
Export.image.toDrive({
  image: classificationOutput,
  description: exportPrefix + '_Raster',
  fileNamePrefix: exportPrefix + '_Raster',
  folder: exportFolder,
  region: exportRegion,
  crs: referenceGrid.crs,
  crsTransform: referenceGrid.transform,
  maxPixels: 1e13,
  fileFormat: 'GeoTIFF',
  formatOptions: {cloudOptimized: true, noData: noDataValue}
});
