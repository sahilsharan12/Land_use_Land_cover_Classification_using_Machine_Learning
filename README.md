# GeoAI: Land Use and Land Cover Classification — Pune, India

Master's dissertation project applying classical machine learning to multisource Earth observation imagery. The original research compared ten classifiers across seven land-cover classes; this repository also contains a newer spatially grouped Random Forest baseline for more robust evaluation.

**Sahil Sharan · MSc Geoinformatics (2023–2025) · Bharati Vidyapeeth Institute of Environment Education and Research, Pune**  
Dissertation: *LULC Mapping Using Various Machine Learning Algorithms* (2024–2025), supervised by Dr. Lakshmi Kantakumar N.

[Thesis results and methodology](docs/thesis-results.md) · [Architecture and spatial validation](docs/architecture.md) · [Run the baseline](#spatially-aware-python-baseline)

## Study area and research objective

The study covers Pune district, Maharashtra, India. It compares supervised classifiers to assess which approaches best distinguish urban development, vegetation, agricultural land and other land cover from satellite-derived features.

![Pune land-cover maps from the original dissertation, CatBoost and XGBoost](docs/assets/catboost-xgboost-maps.jpg)

*Historical dissertation outputs, Figure 13 (printed p. 40). These are not maps produced by a new spatial-validation run.*

Seven thesis classes: **Waterbodies, Forest, Built-up, Barren Land, Shrubland, Fallow Land and Cropland.**

## Dissertation results

| Model | Reported overall accuracy |
| --- | ---: |
| CatBoost | 96.20% |
| XGBoost | 96.02% |
| Random Forest | 95.58% |
| Gradient Tree Boost | 95.58% |
| LightGBM | 95.14% |
| Decision Tree | 93.81% |
| SVM | 91.28% |
| SMILE KNN | 90.74% |
| SMILE CART | 89.82% |
| Logistic Regression | 69.75% |

Source: dissertation Table 4, printed p. 45 (PDF p. 54). The results are historical reported estimates, not newly reproduced or spatially independent performance. Python experiments used a 70/30 random split; the original GEE annexure also includes training features in its validation collection. An inverse-affine row/column indexing issue in the historical notebooks further limits interpretation. The thesis narrative/figure has small rounding/transcription discrepancies; the table above uses Table 4 consistently. See [class-level metrics and methodological notes](docs/thesis-results.md).

**New spatial baseline:** 5 km grouped holdout and a 200-tree Random Forest are implemented, but their accuracy is not yet measured here.

## Data and feature engineering

| Source | Features and resolution |
| --- | --- |
| Sentinel-2 | B2, B3, B4, B5, B8, B11; native 10 m and 20 m bands |
| Temporal spectral indices | Min/max NDVI and MNDWI; the GEE workflow also computes NDBI |
| VIIRS DNB | Mean nighttime radiance (approximately 500 m as reported in dissertation) |
| SRTM DEM | Elevation and derived slope (30 m as reported in dissertation) |

The dissertation's dataset chapter describes January 2024–January 2025; its Annexure 12.2 and the current GEE code use January–September 2024 for the VIIRS composite, and the current Sentinel-2 code also uses that shorter interval. Verify export provenance before reproducing historical results. The Python baseline uses 13 features (six bands, four temporal indices, nighttime radiance, elevation and slope). The GEE classifier uses a distinct 16-feature list and nominal 30 m sampling/export scale. Grid alignment does not increase native sensor resolution.

## GeoAI workflow

```mermaid
flowchart TD
 A[Sentinel-2 imagery] --> B[Cloud masking and temporal indices]
 C[VIIRS nighttime lights and SRTM terrain] --> D[Feature stack]
 B --> D
 E[Seven-class reference samples] --> F[CRS-aware sampling]
 D --> F
 F --> G[Historical experiments]
 F --> H[New 5 km spatial block holdout]
 G --> I[Dissertation model comparison]
 H --> J[200-tree Random Forest]
 J --> K[Confusion matrix and class metrics]
 J --> L[Windowed LZW GeoTIFF inference]
```

The diagram summarizes the research and follow-up pipeline, not a single unified execution path. See [architecture](docs/architecture.md) for the actual spatial baseline.

## Spatially aware Python baseline

The new [baseline](geoai_baseline.py) aligns auxiliary rasters to the reference grid, transforms labels to the raster CRS, samples representative points, excludes invalid pixels, separates 5 km spatial blocks in UTM zone 43N, and predicts in 512 × 512 windows. The output preserves the reference grid and reserves 255 for NoData.

Install dependencies in a Python virtual environment:

```bash
pip install -r requirements.txt
```

Inspect the band descriptions with `gdalinfo "Datasets used/fcc.tif"`. Pass the verified one-based positions corresponding to B2 B3 B4 B5 B8 B11, in that order. For example, only if those positions are confirmed:

```bash
python geoai_baseline.py --bands 2 3 4 5 8 11
```

Outputs: `outputs/metrics.json` (overall accuracy, macro F1, kappa, confusion matrix, user/producer accuracy and split metadata) and `outputs/lulc.tif` (LZW-compressed classified raster). The split fails explicitly if either partition lacks a class. Spatial blocks reduce leakage but do not guarantee geographic independence at block boundaries; buffer-based evaluation and external reference data remain future work.

## Reading the split

The default holdout selects 30% of **blocks**, so the fraction of samples can differ. One representative point per geometry determines its block. Adjacent blocks can still share spatial structure. Review class coverage and mapped errors before using the result elsewhere.


## Historical experiments and Google Earth Engine

Eight original Python notebooks are preserved for research provenance (Random Forest, Decision Tree, Gradient Boosting, SVM, Logistic Regression, LightGBM, XGBoost and CatBoost). The [GEE workflow](LULC%20Classification%20Using%20Machine%20Learning%20in%20Google%20Earth%20Engine/GEE.js) builds spectral and temporal features, runs multiple classifiers and exports maps/accuracy measures. It requires original Code Editor imports (AOI, visualization parameters, reference training and validation collections, including V_ScrubLand). The revised script separates the validation collection and uses consistent training/validation sampling scales; it has not been rerun with the original assets.

## Reproducibility and limitations

- The dissertation results are preserved as historical research evidence; do not use them as claims of geographic generalization.
- The bundled GeoJSON contains 1,559 point/polygon features with seven numeric class IDs (0–6); verify label provenance and band order before interpreting new maps.
- The 5 km spatial split reduces within-block leakage but does not guarantee independence between adjacent blocks. External validation and buffered/grouped repeated splits are recommended.
- The newer baseline and revised GEE code have not yet been validated against the original assets. No model behavior is changed by this documentation update.

[Sahil Sharan](https://github.com/sahilsharan12) · [LinkedIn](https://linkedin.com/in/sahil-sharan7101) · [Email](mailto:sahilsharan7101@gmail.com)
