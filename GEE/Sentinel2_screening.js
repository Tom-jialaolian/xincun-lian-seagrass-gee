// Sentinel-2 screening and final-date verification.
// C-stage candidate rows: row_type = 'B_DATE' and is_C_candidate = 1.

// 1. User inputs

var roiAsset = 'projects/your-project/assets/your_study_area';
var roiLabel = 'your_study_area'; // Short label used only in output names.

var startDate = 'YYYY-MM-DD'; // Inclusive; replace with the first date.
var endDate = 'YYYY-MM-DD';   // Exclusive; replace with the day after the last date.

// Stage B: scene-level metadata cloud threshold.
var cloudPercentThreshold = 60;

// Stage C: minimum fraction of the ROI covered by the daily union of image footprints.
var minimumCoverageRatio = 0.99;

// Stage D: enter dates selected after manual review of the C-stage candidates.
// Leave empty during the first A-C screening run. Fill and rerun for D verification.
var finalSelectedDates = [];

var dSelectionMethod = 'manual_image_quality_review_of_C_stage_candidates_before_classification';
var dSelectionBasis = 'visual_review_of_cloud_fog_shadow_and_other_obstructions';
var dSelectionUsesClassificationResults = 0;

// Optional map preview settings. Cloud Probability is used here only for display.
var cloudProbabilityThreshold = 60;
var addMapLayers = false;
var maxLayersToAdd = 80;
var addFalseColorLayers = false;

var opticalBands = ['B2', 'B3', 'B4', 'B5', 'B8', 'B11'];

var exportFolder = 'GEE_Screening_Results';
var startDateTag = startDate.replace(/-/g, '');
var endDateTag = endDate.replace(/-/g, '');
var screeningRunID = 'SCR_' + roiLabel + '_' + startDateTag + '_' + endDateTag;
var exportFileName = screeningRunID + '_ABCD';

// 2. ROI and general functions

if (!/^\d{4}-\d{2}-\d{2}$/.test(startDate) || !/^\d{4}-\d{2}-\d{2}$/.test(endDate) || endDate <= startDate) {
  throw new Error('Set startDate and endDate as valid YYYY-MM-DD values; endDate must be later and exclusive.');
}

var roi = ee.FeatureCollection(roiAsset);
var region = roi.geometry();

function getUniqueDateList(collection) {
  return ee.List(collection.aggregate_array('system:time_start'))
    .map(function(time) {
      return ee.Date(time).format('YYYY-MM-dd');
    })
    .distinct()
    .sort();
}

function getCoverageRatio(dateImages, roiGeometry) {
  var dailyFootprint = dateImages.geometry();
  var coveredArea = roiGeometry
    .intersection(dailyFootprint, ee.ErrorMargin(1))
    .area(1);
  return ee.Number(coveredArea)
    .divide(roiGeometry.area(1))
    .min(1);
}

// 3. A stage: retrieve intersecting Sentinel-2 source images

var s2Raw = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(region)
  .filterDate(startDate, endDate);

var A = s2Raw.size();
var aDates = getUniqueDateList(s2Raw);
var a = aDates.size();

// 4. B stage: scene-level CLOUDY_PIXEL_PERCENTAGE screening

var s2Primary = s2Raw.filter(
  ee.Filter.lte('CLOUDY_PIXEL_PERCENTAGE', cloudPercentThreshold)
);

var B = s2Primary.size();
var bDates = getUniqueDateList(s2Primary);
var b = bDates.size();

var s2Clouds = ee.ImageCollection('COPERNICUS/S2_CLOUD_PROBABILITY')
  .filterBounds(region)
  .filterDate(startDate, endDate);

var s2Joined = ee.ImageCollection(ee.Join.saveFirst('cloud_probability').apply({
  primary: s2Primary,
  secondary: s2Clouds,
  condition: ee.Filter.equals({
    leftField: 'system:index',
    rightField: 'system:index'
  })
})).filter(ee.Filter.notNull(['cloud_probability']));

// 5. C stage: daily image-footprint coverage of the ROI

var dateSummary = ee.FeatureCollection(bDates.map(function(dateStr) {
  dateStr = ee.String(dateStr);
  var dateStart = ee.Date(dateStr);
  var dateEnd = dateStart.advance(1, 'day');
  var dateImages = s2Primary.filterDate(dateStart, dateEnd);
  var coverageRatio = getCoverageRatio(dateImages, region);
  var isCandidate = ee.Number(ee.Algorithms.If(
    coverageRatio.gte(minimumCoverageRatio), 1, 0
  ));

  var dateTag = dateStr.replace('-', '').replace('-', '');

  return ee.Feature(null, {
    row_type: 'B_DATE',
    sort_key: dateStart.millis(),
    screening_run_id: screeningRunID,
    roi_label: roiLabel,
    date: dateStr,
    date_tag: dateTag,
    B_image_count_on_date: dateImages.size(),
    coverage_ratio: coverageRatio,
    is_C_candidate: isCandidate,
    B_mean_CLOUDY_PIXEL_PERCENTAGE: dateImages.aggregate_mean('CLOUDY_PIXEL_PERCENTAGE'),
    B_min_CLOUDY_PIXEL_PERCENTAGE: dateImages.aggregate_min('CLOUDY_PIXEL_PERCENTAGE'),
    B_max_CLOUDY_PIXEL_PERCENTAGE: dateImages.aggregate_max('CLOUDY_PIXEL_PERCENTAGE'),
    B_system_index_list: ee.List(dateImages.aggregate_array('system:index')).join(', ')
  });
}));

var candidateDateSummary = dateSummary.filter(ee.Filter.eq('is_C_candidate', 1));
var candidateDates = ee.List(candidateDateSummary.aggregate_array('date')).sort();
var C = ee.Number(ee.Algorithms.If(
  candidateDateSummary.size().gt(0),
  candidateDateSummary.aggregate_sum('B_image_count_on_date'),
  0
));
var c = candidateDateSummary.size();

// 6. D stage: verify selected dates against the C-stage candidate list

var finalSelectedDateList = ee.List(finalSelectedDates);
var dDatesOutsideC = finalSelectedDateList.removeAll(candidateDates);
var dDatesOutsideCCount = dDatesOutsideC.size();

var finalSelectedSummary = ee.FeatureCollection(finalSelectedDateList.map(function(dateStr) {
  dateStr = ee.String(dateStr);
  var dateStart = ee.Date(dateStr);
  var dateEnd = dateStart.advance(1, 'day');
  var rawDateImages = s2Raw.filterDate(dateStart, dateEnd);
  var dateTag = dateStr.replace('-', '').replace('-', '');
  return ee.Feature(null, {
    row_type: 'D_DATE',
    sort_key: ee.Number(dateStart.millis()).add(1),
    screening_run_id: screeningRunID,
    roi_label: roiLabel,
    date: dateStr,
    date_tag: dateTag,
    is_C_candidate: ee.Number(ee.Algorithms.If(candidateDates.contains(dateStr), 1, 0)),
    D_raw_source_image_count_on_date: rawDateImages.size(),
    D_raw_system_index_list: ee.List(rawDateImages.aggregate_array('system:index')).join(', ')
  });
}));

var D = ee.Number(ee.Algorithms.If(
  finalSelectedSummary.size().gt(0),
  finalSelectedSummary.aggregate_sum('D_raw_source_image_count_on_date'),
  0
));
var d = finalSelectedDateList.size();

// 7. Summary and CSV export

var runSummary = ee.FeatureCollection([ee.Feature(null, {
  row_type: 'SUMMARY',
  sort_key: 0,
  screening_run_id: screeningRunID,
  roi_label: roiLabel,
  start_date: startDate,
  end_date_exclusive: endDate,
  A_raw_source_image_count: A,
  a_raw_unique_date_count: a,
  B_cloud_filtered_source_image_count: B,
  b_cloud_filtered_unique_date_count: b,
  B_CLOUDY_PIXEL_PERCENTAGE_threshold: cloudPercentThreshold,
  C_candidate_source_image_count: C,
  c_candidate_unique_date_count: c,
  C_minimum_coverage_ratio: minimumCoverageRatio,
  D_final_selected_raw_source_image_count: D,
  d_final_selected_unique_date_count: d,
  D_final_selected_date_list: finalSelectedDateList.join(', '),
  D_selection_method: dSelectionMethod,
  D_selection_basis: dSelectionBasis,
  D_selection_uses_classification_results: dSelectionUsesClassificationResults,
  D_dates_outside_C_count: dDatesOutsideCCount,
  D_dates_outside_C_list: dDatesOutsideC.join(', '),
  cloud_probability_threshold_for_display: cloudProbabilityThreshold
})]);

var combinedExport = runSummary
  .merge(dateSummary)
  .merge(finalSelectedSummary)
  .sort('sort_key');

var exportFields = [
  'row_type', 'sort_key', 'screening_run_id', 'roi_label',
  'start_date', 'end_date_exclusive', 'date', 'date_tag',
  'A_raw_source_image_count', 'a_raw_unique_date_count',
  'B_cloud_filtered_source_image_count', 'b_cloud_filtered_unique_date_count',
  'B_CLOUDY_PIXEL_PERCENTAGE_threshold',
  'C_candidate_source_image_count', 'c_candidate_unique_date_count',
  'C_minimum_coverage_ratio',
  'D_final_selected_raw_source_image_count', 'd_final_selected_unique_date_count',
  'D_final_selected_date_list', 'D_selection_method', 'D_selection_basis',
  'D_selection_uses_classification_results', 'D_dates_outside_C_count',
  'D_dates_outside_C_list', 'cloud_probability_threshold_for_display',
  'B_image_count_on_date', 'coverage_ratio', 'is_C_candidate',
  'B_mean_CLOUDY_PIXEL_PERCENTAGE', 'B_min_CLOUDY_PIXEL_PERCENTAGE',
  'B_max_CLOUDY_PIXEL_PERCENTAGE', 'B_system_index_list',
  'D_raw_source_image_count_on_date', 'D_raw_system_index_list'
];

print('ROI', roiLabel, region);
print('A: raw Sentinel-2 source images', A);
print('a: raw unique dates', a);
print('B: source images after metadata cloud screening', B);
print('b: unique dates after metadata cloud screening', b);
print('C: source images on coverage-qualified dates', C);
print('c: coverage-qualified candidate dates', c);
print('C-stage candidate dates', candidateDates);
print('D: raw source images on manually selected dates', D);
print('d: manually selected dates', d);
print('D dates outside C-stage candidates (expected 0)', dDatesOutsideCCount, dDatesOutsideC);

Export.table.toDrive({
  collection: combinedExport,
  description: exportFileName,
  folder: exportFolder,
  fileNamePrefix: exportFileName,
  fileFormat: 'CSV',
  selectors: exportFields
});

// 8. Optional map preview

function normalizePreviewImage(image) {
  return image.select(opticalBands).divide(10000).toFloat()
    .copyProperties(image, ['system:time_start', 'system:index', 'CLOUDY_PIXEL_PERCENTAGE']);
}

function maskPreviewImage(image) {
  var cloudProbability = ee.Image(image.get('cloud_probability')).select('probability');
  return normalizePreviewImage(image).updateMask(cloudProbability.lt(cloudProbabilityThreshold));
}

function makeDailyPreview(dateStr) {
  var dateStart = ee.Date(dateStr);
  var dateEnd = dateStart.advance(1, 'day');
  var primaryDateImages = s2Primary.filterDate(dateStart, dateEnd);
  var joinedDateImages = s2Joined.filterDate(dateStart, dateEnd);
  var cloudProbabilityComplete = joinedDateImages.size()
    .eq(primaryDateImages.size())
    .and(primaryDateImages.size().gt(0));
  var previewCollection = ee.ImageCollection(ee.Algorithms.If(
    cloudProbabilityComplete,
    joinedDateImages.map(maskPreviewImage),
    primaryDateImages.map(normalizePreviewImage)
  ));
  return previewCollection.median().clip(region).select(opticalBands);
}

var rgbVis = {bands: ['B4', 'B3', 'B2'], min: 0.0, max: 0.2, gamma: 1.5};
var falseColorVis = {bands: ['B8', 'B4', 'B3'], min: 0.0, max: 0.3, gamma: 1.5};

Map.centerObject(region, 12);
Map.addLayer(roi, {color: 'yellow'}, roiLabel + '_ROI', true);

if (addMapLayers) {
  candidateDates.evaluate(function(dateList) {
    if (!dateList || dateList.length === 0) {
      print('No C-stage coverage-qualified candidate dates were found.');
      return;
    }
    var showList = dateList.slice(0, maxLayersToAdd);
    if (dateList.length > maxLayersToAdd) {
      print('Only the first ' + maxLayersToAdd + ' candidate-date layers are added to the map.');
    }
    showList.forEach(function(dateStr) {
      var preview = makeDailyPreview(dateStr);
      Map.addLayer(preview, rgbVis, dateStr + '_RGB', false);
      if (addFalseColorLayers) {
        Map.addLayer(preview, falseColorVis, dateStr + '_FalseColor', false);
      }
    });
  });
} else {
  print('Candidate-date map layers are disabled; screening statistics and CSV export are unaffected.');
}
