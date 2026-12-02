// Sentinel-2 preprocessing and sample spectral extraction
// One ROI and one observation date per run.

// 1. User inputs

var roiAsset = 'projects/your-project/assets/your_study_area';
var samplePointsAsset = 'projects/your-project/assets/your_labelled_sample_points';

var sceneLabel = 'your_study_area';
var specificDate = 'YYYY-MM-DD';
// Changing this seed changes stable_random; regenerate the _Samples Asset.
var randomSeed = 42;

// Keep all source tiles for the selected date; pixel-level cloud masking uses cloudProbabilityThreshold.
var sceneCloudPercentageThreshold = 100;
var cloudProbabilityThreshold = 60;

var modelBands = ['B1', 'B2', 'B3', 'B4', 'B5', 'B8', 'B8A'];
var native10mBands = ['B2', 'B3', 'B4', 'B8'];
var resampledBands = ['B1', 'B5', 'B8A'];
var exportScale = 10;

// Fixed 10 m grid; change the CRS and affine transform together for another projection zone.
var exportCrs = 'EPSG:32649';
var exportTransform = [10, 0, 0, 0, -10, 10000000];

var outputAssetFolder = 'projects/your-project/assets/Seagrass';
var dateTag = specificDate.replace(/-/g, '');
var sceneID = sceneLabel + '_' + dateTag;
var modelCompositeAssetId = outputAssetFolder + '/' + sceneID + '_ModelComposite';
var samplesAssetId = outputAssetFolder + '/' + sceneID + '_Samples';

// 2. ROI and Sentinel-2 / Cloud Probability matching

var roi = ee.FeatureCollection(roiAsset);
var region = roi.geometry();
var dateEnd = ee.Date(specificDate).advance(1, 'day');

var s2Raw = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(region)
  .filterDate(specificDate, dateEnd)
  .filter(ee.Filter.lte('CLOUDY_PIXEL_PERCENTAGE', sceneCloudPercentageThreshold));

var s2Clouds = ee.ImageCollection('COPERNICUS/S2_CLOUD_PROBABILITY')
  .filterBounds(region)
  .filterDate(specificDate, dateEnd);

var joinedCollection = ee.ImageCollection(ee.Join.saveFirst('cloud_probability').apply({
  primary: s2Raw,
  secondary: s2Clouds,
  condition: ee.Filter.equals({
    leftField: 'system:index',
    rightField: 'system:index'
  })
})).filter(ee.Filter.notNull(['cloud_probability']));

print('Sentinel-2 source tiles', s2Raw.size());
print('Tiles matched to Cloud Probability', joinedCollection.size());

// 3. Seven-band reflectance preprocessing and same-day median composite

function preprocessImage(image) {
  var native10m = image.select(native10mBands)
    .divide(10000)
    .toFloat();

  var coarseTo10m = image.select(resampledBands)
    .divide(10000)
    .toFloat()
    .resample('bilinear');

  var reflectance = native10m.addBands(coarseTo10m).select(modelBands);
  var cloudProbability = ee.Image(image.get('cloud_probability')).select('probability');

  return reflectance
    .updateMask(cloudProbability.lt(cloudProbabilityThreshold))
    .copyProperties(image, [
      'system:time_start', 'system:index', 'PRODUCT_ID', 'MGRS_TILE',
      'CLOUDY_PIXEL_PERCENTAGE', 'MEAN_SOLAR_ZENITH_ANGLE',
      'MEAN_SOLAR_AZIMUTH_ANGLE', 'SENSING_ORBIT_NUMBER',
      'SENSING_ORBIT_DIRECTION', 'PROCESSING_BASELINE',
      'SPACECRAFT_NAME', 'DATATAKE_IDENTIFIER'
    ]);
}

var preprocessedCollection = joinedCollection.map(preprocessImage);
// Apply the fixed output grid to the composite and sample extraction.
var referenceProjection = ee.Projection(exportCrs, exportTransform);
var projectionInfo = referenceProjection.getInfo();

var modelComposite = preprocessedCollection
  .median()
  .setDefaultProjection(referenceProjection)
  .clip(region)
  .select(modelBands)
  .rename(modelBands)
  .set({
    scene_id: sceneID,
    observation_date: specificDate,
    scene_cloud_percentage_threshold: sceneCloudPercentageThreshold,
    cloud_probability_threshold: cloudProbabilityThreshold
  });

// 4. Prepare sample points

// Required numeric 'class' values: 0 = Seagrass, 1 = ODW, 2 = Sand.
var inputSamplePoints = ee.FeatureCollection(samplePointsAsset);

function prepareSampleFeatures(feature) {
  feature = ee.Feature(feature);
  var classValue = ee.Number(feature.get('class')).int();
  var coords = feature.geometry().coordinates();
  var lon = ee.Number(coords.get(0));
  var lat = ee.Number(coords.get(1));
  var coordID = lon.format('%.8f').cat('_').cat(lat.format('%.8f'));
  var sampleID = classValue.format().cat('_').cat(coordID);

  var stableRandom = lon.multiply(12.9898)
    .add(lat.multiply(78.233))
    .add(classValue.multiply(37.719))
    .add(ee.Number(randomSeed).multiply(0.001))
    .sin()
    .multiply(43758.5453);
  stableRandom = stableRandom.subtract(stableRandom.floor());

  var classLabel = ee.String(ee.Algorithms.If(
    classValue.eq(0), 'Seagrass',
    ee.Algorithms.If(classValue.eq(1), 'ODW', 'Sand')
  ));

  return feature.set({
    class: classValue,
    class_label: classLabel,
    coord_id: coordID,
    sample_id: sampleID,
    stable_random: stableRandom,
    sample_lon: lon,
    sample_lat: lat,
    scene_id: sceneID,
    sample_batch: 'SMP_' + sceneID
  });
}

var preparedSamplePoints = inputSamplePoints.map(prepareSampleFeatures);

// 5. Extract seven-band spectral values and export Assets

var sampleImage = modelComposite.select(modelBands).addBands(
  ee.Image.pixelLonLat().rename(['pixel_lon', 'pixel_lat'])
);

var sampleProperties = [
  'class', 'class_label', 'coord_id', 'sample_id',
  'stable_random', 'sample_lon', 'sample_lat', 'scene_id', 'sample_batch'
];

// Keep samples with valid values in all seven model bands.
var extractedSamples = sampleImage.sampleRegions({
  collection: preparedSamplePoints,
  properties: sampleProperties,
  scale: exportScale,
  projection: referenceProjection,
  geometries: false
}).filter(ee.Filter.notNull(modelBands));

print('Input sample points', inputSamplePoints.size());
print('Extracted samples', extractedSamples.size());
print('Extracted Seagrass samples', extractedSamples.filter(ee.Filter.eq('class', 0)).size());
print('Extracted ODW samples', extractedSamples.filter(ee.Filter.eq('class', 1)).size());
print('Extracted Sand samples', extractedSamples.filter(ee.Filter.eq('class', 2)).size());

Export.image.toAsset({
  image: modelComposite,
  description: sceneID + '_ModelComposite',
  assetId: modelCompositeAssetId,
  region: region,
  crs: projectionInfo.crs,
  crsTransform: projectionInfo.transform,
  maxPixels: 1e13,
  pyramidingPolicy: {'.default': 'mean'}
});

Export.table.toAsset({
  collection: extractedSamples,
  description: sceneID + '_Samples',
  assetId: samplesAssetId
});

print('Model composite', modelComposite);
print('Model composite Asset', modelCompositeAssetId);
print('Sample Asset', samplesAssetId);

Map.centerObject(region, 12);
Map.addLayer(roi, {color: 'yellow'}, sceneID + '_ROI', true);
Map.addLayer(modelComposite, {
  bands: ['B4', 'B3', 'B2'],
  min: 0.0,
  max: 0.2,
  gamma: 1.5
}, sceneID + '_RGB', true);
