# Sentinel-2 Seagrass Mapping: GEE Core Algorithms

This repository contains five Google Earth Engine (GEE) JavaScript modules adapted from the original research code for Sentinel-2 image screening, preprocessing, SVM/RF parameter tuning, classification, and accuracy assessment.

## Repository structure

```text
xincun-lian-seagrass-gee/
├── GEE/
│   ├── Sentinel2_screening.js
│   ├── Sentinel2_preprocessing.js
│   ├── SVM_RF_parameter_tuning.js
│   ├── Seagrass_classification.js
│   └── Seagrass_accuracy_assessment.js
├── LICENSE
└── README.md
```

## Modules and execution order

| Order | Module | Function |
|---|---|---|
| 01 | `Sentinel2_screening.js` | Retrieve imagery, screen candidate dates, and verify manually selected dates |
| 02 | `Sentinel2_preprocessing.js` | Preprocess imagery, extract sample spectra, and export the model composite and sample table as Assets |
| 03 | `SVM_RF_parameter_tuning.js` | Tune SVM and RF parameters using five-fold cross-validation and export the results as a CSV |
| 04 | `Seagrass_classification.js` | Train the models with the selected parameters and export classification maps and class probabilities |
| 05 | `Seagrass_accuracy_assessment.js` | Evaluate model performance using the reserved Origin-test samples |

Run the modules in order. Modules 02–05 are run separately for each observation date using the corresponding imagery and sample Assets.

## Workflow

1. **Module 01:** Set the ROI and date range. For the initial run, leave `finalSelectedDates` empty and run the screening stages to obtain candidate dates. Review the imagery, enter the selected dates, and run the date-verification stage.
2. **Module 02:** Set the ROI, sample-point Asset for the selected date, date, and output Asset folder. Start the two export tasks for the model composite and sample table.
3. **Module 03:** Set the `_Samples` Asset exported by Module 02. Run parameter tuning and export the results CSV.
4. **Module 04:** Set the same `_Samples` Asset, the `_ModelComposite` Asset exported by Module 02, and the ROI. Enter the selected parameters, run classification, and export the GeoTIFF.
5. **Module 05:** Set the same `_Samples` Asset and enter the same selected parameters used in Module 04. Run the assessment and export the results CSV.

**Parameter entry:** In the Module 03 CSV, locate the SVM and RF records marked `is_best = 1`. Enter the selected values in `bestParameters` in Modules 04 and 05 using the following field mapping:

| Module 03 CSV field | Modules 04–05 JS field |
|---|---|
| `gamma` | `bestParameters.svm.gamma` |
| `cost` | `bestParameters.svm.cost` |
| `variables_per_split` | `bestParameters.rf.variablesPerSplit` |
| `min_leaf` | `bestParameters.rf.minLeaf` |
| `bag_fraction` | `bestParameters.rf.bagFraction` |

The RF tree count is fixed at 500.

## Main algorithm settings

- **Model input bands:** `B1`, `B2`, `B3`, `B4`, `B5`, `B8`, and `B8A`.
- **Preprocessing:** Reflectance is divided by 10,000; `B1`, `B5`, and `B8A` are bilinearly resampled; pixels with Cloud Probability below 60 are retained; same-day median composites are generated.
- **Image screening:** Module 01 uses a scene-level cloud-cover threshold of 60% and a daily image-footprint coverage threshold of 0.99 for the ROI. In Module 02, the scene-level cloud-cover threshold is 100% for the selected date, followed by pixel-level cloud masking.
- **Spatial grid:** `EPSG:32649`, with affine transform `[10, 0, 0, 0, -10, 10000000]`. For use in another projection zone, update both the CRS and affine transform in Module 02.
- **Sample classes:** `class = 0` for Seagrass, `1` for ODW, and `2` for Sand.
- **Sample split:** Approximately 20% of samples from each class are reserved for Origin-test; the remaining approximately 80% are used for five-fold cross-validation.
- **Parameter tuning:** 49 SVM combinations and 84 RF combinations are evaluated. The best combination is selected lexicographically by higher mean seagrass F1, lower F1 standard deviation, higher mean OA, and lower OA standard deviation.
- **Classification output:** The GeoTIFF contains RF and SVM classification maps and the three class-probability bands for each model (eight bands in total). Class codes are 1 = Seagrass, 2 = ODW, and 3 = Sand. Probabilities are stored as integer values from 0 to 10,000. The NoData value for all eight bands is 65,535.

## Required inputs and configuration

Set the configuration variables at the beginning of each module:

- **Module 01:** `roiAsset`, `roiLabel`, `startDate`, `endDate`, `finalSelectedDates`.
- **Module 02:** `roiAsset`, `samplePointsAsset`, `sceneLabel`, `specificDate`, `outputAssetFolder`.
- **Module 03:** `samplesAsset`, `randomSeed`, `originTestRatio`, `kFolds`, and CSV export name.
- **Module 04:** `samplesAsset`, `modelCompositeAsset`, `roiAsset`, `randomSeed`, `originTestRatio`, `kFolds`, `bestParameters`.
- **Module 05:** `samplesAsset`, `randomSeed`, `originTestRatio`, `kFolds`, `bestParameters`.

The sample-point Asset must be a point FeatureCollection with a numeric `class` property. In Module 02, `randomSeed` is used to calculate `stable_random`; in Modules 03–05, `randomSeed` controls the RF random process. Keep the random seed, `originTestRatio`, and `kFolds` consistent across Modules 03–05. If the Module 02 seed is changed, regenerate and use the new `_Samples` Asset.

