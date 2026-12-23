# Change Logs

## 1.22.0

* OneVsRestClassifier: predict from the decision function if the wrapped
  classifier has no `predict_proba` (`SVC`, `LinearSVC`, `RidgeClassifier`, ...),
  and use the threshold 0 for multilabel raw scores
  [#1381](https://github.com/onnx/sklearn-onnx/pull/1381).
* Test and declare Python 3.14 support
  [#1350](https://github.com/onnx/sklearn-onnx/pull/1350).
* Convert SimpleImputer when `missing_values` is an integer such as `0` or `-1`
  (or a numpy scalar) instead of raising "Unsupported proposed value"
  [#1332](https://github.com/onnx/sklearn-onnx/pull/1332).
* IsolationForest: the graph node count no longer grows with the number of trees
  (one TreeEnsembleRegressor from `ai.onnx.ml` opset 1 for the whole forest),
  scores are computed in float64 so labels match scikit-learn when the decision is
  0, and `max_features < 1.0`, double and integer inputs are supported; the
  converter now requires opset 7 or later for the main domain
  [#1128](https://github.com/onnx/sklearn-onnx/issues/1128). With
  `target_opset={"": 21, "ai.onnx.ml": 5}` (onnxruntime 1.21 or later), it uses
  `TreeEnsemble` and computes labels exactly as scikit-learn does; `ai.onnx.ml`
  opset 5 can now be requested explicitly
  [#1304](https://github.com/onnx/sklearn-onnx/pull/1304).

## 1.21.0

* Require Python 3.10 or later; Python 3.8 and 3.9 are no longer supported
  [#1298](https://github.com/onnx/sklearn-onnx/pull/1298).
* Preserve double bin boundaries and output types in KBinsDiscretizer
  [#1314](https://github.com/onnx/sklearn-onnx/pull/1314), and distinct double
  categories and fitted missing values in OrdinalEncoder
  [#1313](https://github.com/onnx/sklearn-onnx/pull/1313).
* Fix multi-output decision trees to preserve fractional probabilities and
  float32 split boundaries [#1334](https://github.com/onnx/sklearn-onnx/pull/1334),
  [#1340](https://github.com/onnx/sklearn-onnx/pull/1340).
* Support MLPRegressor with Poisson loss [#1335](https://github.com/onnx/sklearn-onnx/pull/1335),
  and fix the final knot in degree-zero spline conversion
  [#1336](https://github.com/onnx/sklearn-onnx/pull/1336).
* Preserve multiclass SVC tie-breaking [#1338](https://github.com/onnx/sklearn-onnx/pull/1338),
  binary LinearDiscriminantAnalysis probabilities [#1341](https://github.com/onnx/sklearn-onnx/pull/1341),
  and binary StackingClassifier score columns [#1339](https://github.com/onnx/sklearn-onnx/pull/1339).
* Preserve LabelBinarizer integer indicator values [#1311](https://github.com/onnx/sklearn-onnx/pull/1311),
  Binarizer double threshold equality [#1307](https://github.com/onnx/sklearn-onnx/pull/1307),
  and PolynomialFeatures product precision and bias dtype [#1316](https://github.com/onnx/sklearn-onnx/pull/1316).
* Preserve missing observations in PowerTransformer outputs
  [#1317](https://github.com/onnx/sklearn-onnx/pull/1317).
* Fix DummyClassifier majority selection [#1309](https://github.com/onnx/sklearn-onnx/pull/1309),
  small nonzero Normalizer rows [#1310](https://github.com/onnx/sklearn-onnx/pull/1310),
  single-column selection [#1325](https://github.com/onnx/sklearn-onnx/pull/1325),
  and empty training features in SimpleImputer [#1329](https://github.com/onnx/sklearn-onnx/pull/1329).
* Fix optimized Matérn kernel distances [#1326](https://github.com/onnx/sklearn-onnx/pull/1326),
  hard bagging votes [#1327](https://github.com/onnx/sklearn-onnx/pull/1327),
  SGDOneClassSVM zero-score labels [#1308](https://github.com/onnx/sklearn-onnx/pull/1308),
  and OneVsOneClassifier label mapping [#1328](https://github.com/onnx/sklearn-onnx/pull/1328).
* Add `score_samples` support for OneClassSVM [#1323](https://github.com/onnx/sklearn-onnx/pull/1323).
* Preserve learned missing-value routing in tree converters
  [#1254](https://github.com/onnx/sklearn-onnx/pull/1254), fix GaussianProcessRegressor
  standard deviations with one-dimensional targets [#1252](https://github.com/onnx/sklearn-onnx/pull/1252),
  and propagate pipeline `raw_scores` options [#1247](https://github.com/onnx/sklearn-onnx/pull/1247).
* Remove cyclic dependencies between converter and parser registration and between
  algebra operators and their generated subclasses, preserving existing APIs.
* Fix ColumnTransformer boolean column masks, including remainder columns
* Make PassiveAggressiveClassifier and PassiveAggressiveRegressor optional so that
  skl2onnx still imports with scikit-learn 1.10, which removes them
  [#1286](https://github.com/onnx/sklearn-onnx/issues/1286)
* Fix KNNImputer conversion failing at inference when a row has only missing values
* Fix OrdinalEncoder infrequent category mappings for multiple features in one
  input tensor
* Preserve reordered and repeated columns when a ColumnTransformer selects as many
  columns as its input width [#1281](https://github.com/onnx/sklearn-onnx/issues/1281)
* Preserve signed int64 class labels when converting classifiers with an explicit
  class lookup, including LogisticRegression with double inputs
* Fix HistGradientBoostingRegressor conversion with `loss='poisson'` or `loss='gamma'`:
  the converted model returned the raw prediction instead of applying the exponential link
* Fix Normalizer conversion for `norm='max'` (scikit-learn divides by the maximum
  absolute value) and keep rows of zeros at zero with double inputs
  [#793](https://github.com/onnx/sklearn-onnx/issues/793)
* Add support for temperature scaling in CalibratedClassifierCV
  [#1267](https://github.com/onnx/sklearn-onnx/issues/1267)
* Fix VotingClassifier and VotingRegressor conversion when `weights` is a list
  or an estimator is set to `'drop'`
* Convert VotingClassifier with `flatten_transform=True`, the scikit-learn default
  [#867](https://github.com/onnx/sklearn-onnx/issues/867)
* QuadraticDiscriminantAnalysis: the label output is 1D (shape `(N,)`) like `predict`,
  it was `(1, N)`
* SGDClassifier with `loss='modified_huber'`: the multiclass label follows the
  decision function like `predict`, instead of the (possibly tied) probabilities
* Fix isotonic CalibratedClassifierCV to interpolate between calibrator thresholds instead of rounding to the nearest one [#1151](https://github.com/onnx/sklearn-onnx/issues/1151)
* Fix BayesianRidge standard-deviation conversion to use the correct
  predictive variance.
* Updated CI to test scikit-learn==1.9.0 while keeping scikit-learn==1.8.0
  [#1257](https://github.com/onnx/sklearn-onnx/issues/1257)
* Supports DummyRegressor and DummyClassifier [#1238](https://github.com/onnx/sklearn-onnx/issues/1238)
* Fix TunedThresholdClassifierCV converter threshold application; add FixedThresholdClassifier converter [#1226](https://github.com/onnx/sklearn-onnx/issues/1226)
* Fix significant output discrepancies in HistGradientBoosting ONNX conversion for float32 inputs [#1227](https://github.com/onnx/sklearn-onnx/issues/1227)
* Fix input names silently renamed to C-style identifiers, breaking inference [#1235](https://github.com/onnx/sklearn-onnx/issues/1235)
* Expose parse_sklearn_submodel as public API for meta-estimator parsing [#1233](https://github.com/onnx/sklearn-onnx/issues/1233)
* Fix to_onnx failure on LinearRegressor with multi-column DataFrame input [#1234](https://github.com/onnx/sklearn-onnx/issues/1234)
* Add converter for IterativeImputer [#1230](https://github.com/onnx/sklearn-onnx/issues/1230)
* Fix float64+OHE mixed ColumnTransformer input type inference regression [#1229](https://github.com/onnx/sklearn-onnx/issues/1229)
* Fix converter for RadiusNeighborsClassifier, RadiusNeighborsRegressor [#1219](https://github.com/onnx/sklearn-onnx/issues/1219)
* Add ONNX converter for SplineTransformer [#1228](https://github.com/onnx/sklearn-onnx/issues/1228)

## 1.20.0

* Update CI to scikit-learn==1.8.0
  [#1219](https://github.com/onnx/sklearn-onnx/issues/1219)
* When creating OrdinalExporter, respect infrequent categories attribute
  [#1217](https://github.com/onnx/sklearn-onnx/issues/1217)
* Adds __sklearn_is_fitted__ to CastTransformer
  [#1209](https://github.com/onnx/sklearn-onnx/issues/1209)
* Fixes missing dimension (number of features) in StackingClassifier
  [#1201](https://github.com/onnx/sklearn-onnx/issues/1201)
* Fixes CastTransformer output type
  [#1200](https://github.com/onnx/sklearn-onnx/issues/1200)
* Fixes unknown_value=np.nan in OrdinalEncoder
  [#1198](https://github.com/onnx/sklearn-onnx/issues/1198)
* Enhance OrdinalEncoder conversion to handle infrequent categories
  [#1195](https://github.com/onnx/sklearn-onnx/issues/1195)
* Errors in validating Inputs and Outputs of operators raise
  dedicated exceptions instead of generic RuntimeError
  [#1205] (https://github.com/onnx/sklearn-onnx/pull/1205)

## 1.19.1

* Fix QDA converter crashing on string labels and incorrect shape calculation
  [#1169](https://github.com/onnx/sklearn-onnx/issues/1169)
* Remove import of split_complex_to_pairs
  [#1182](https://github.com/onnx/sklearn-onnx/issues/1182)
* Removes dependency on onnxconverter-common
  [#1179](https://github.com/onnx/sklearn-onnx/issues/1179)
* Implements converter for QuantileTransformer
  [#1164](https://github.com/onnx/sklearn-onnx/issues/1164),
* Refactors KNNImputer converter with local function to match
  scikit-learn's implementation, the code was partially
  automatically generated from an equivalent implementation
  in pytorch and exported into ONNX
  [#1167](https://github.com/onnx/sklearn-onnx/issues/1167),
  [#1165](https://github.com/onnx/sklearn-onnx/issues/1165)
* Add support to sklearn TargetEncoder
  [#1137](https://github.com/onnx/sklearn-onnx/issues/1137)
* Fixes missing WhiteKernel with return_std=True #1163
  [#1163](https://github.com/onnx/sklearn-onnx/issues/1163)
* Fix empty column selector
  [#1159](https://github.com/onnx/sklearn-onnx/issues/1159)
* Fix conversion for XGBClassifier and XGBRegressor
  [#1157](https://github.com/onnx/sklearn-onnx/issues/1157)
* Test SelectKBest + StandardScaler pipeline
  [#1156](https://github.com/onnx/sklearn-onnx/issues/1156)
* Fix np.NAN into np.nan,
  [#1148](https://github.com/onnx/sklearn-onnx/issues/1148)

## 1.18.0

* Converter for OneHotEncoder does not add a concat operator if not needed,
  [#1110](https://github.com/onnx/sklearn-onnx/pull/1110)
* Function ``to_onnx`` now forces the main opset to be equal to the
  value speficied by the user (parameter ``target_opset``),
  [#1109](https://github.com/onnx/sklearn-onnx/pull/1109)
* Add converter for TunedThresholdClassifierCV,
  [#1107](https://github.com/onnx/sklearn-onnx/pull/1107)
* Update and Fix documentation
  [#1113](https://github.com/onnx/sklearn-onnx/pull/1113)
* Support fill_value for SimpleImputer with string data
  [#1123](https://github.com/onnx/sklearn-onnx/pull/1123)
* Remove unnecessary options for Regressor
  [#1124](https://github.com/onnx/sklearn-onnx/pull/1124)
* OrdinalEncoder handle encoded_missing_value and unknown_value
  [#1132](https://github.com/onnx/sklearn-onnx/pull/1132)
* Create output_onnx_single_probability.py
  [#1139](https://github.com/onnx/sklearn-onnx/pull/1139),
  [#1141](https://github.com/onnx/sklearn-onnx/pull/1141)

## 1.17.0 (development)

* Upgrade the maximum supported opset to 21,
  update requirements to scikit-learn>=1.1,
  older versions are not tested anymore,
  [#1098](https://github.com/onnx/sklearn-onnx/pull/1098)
* Support infrequent categories for OneHotEncoder
  [#1029](https://github.com/onnx/sklearn-onnx/pull/1029)
* Support kernel Matern in Gaussian Process
  [#978](https://github.com/onnx/sklearn-onnx/pull/978)
* Fix for multidimensional gaussian process
  [#1097](https://github.com/onnx/sklearn-onnx/pull/1097)
* Minor fixes to support scikit-learn==1.5.0
  [#1095](https://github.com/onnx/sklearn-onnx/pull/1095)
* Fix the conversion of pipeline including pipelines,
  issue [#1069](https://github.com/onnx/sklearn-onnx/pull/1069),
  [#1072](https://github.com/onnx/sklearn-onnx/pull/1072)
* Fix unexpected type for intercept in PoissonRegressor and GammaRegressor
  [#1070](https://github.com/onnx/sklearn-onnx/pull/1070)
* Add support for scikit-learn 1.4.0,
  [#1058](https://github.com/onnx/sklearn-onnx/pull/1058),
  fixes issues [Many examples in the gallery are showing "broken"](https://github.com/onnx/sklearn-onnx/pull/1057),
  [TFIDF vectorizer target_opset issue](https://github.com/onnx/sklearn-onnx/pull/1055),
  [Tfidfvectorizer with sublinear_tf fails, despite opset version set to greater than 11](https://github.com/onnx/sklearn-onnx/pull/996).

## 1.16.0

* Supports cosine distance (LocalOutlierFactor, ...)
  [#1050](https://github.com/onnx/sklearn-onnx/pull/1050),
* Supports multiple columns for OrdinalEncoder
  [#1044](https://github.com/onnx/sklearn-onnx/pull/1044) (by @max-509)
* Add an example on how to handle FunctionTransformer
  [#1042](https://github.com/onnx/sklearn-onnx/pull/1042),
  Versions of `scikit-learn < 1.0` are not tested any more.
* Supports lists of strings as inputs for FeatureHasher
  [#1025](https://github.com/onnx/sklearn-onnx/pull/1036),
  [#1036](https://github.com/onnx/sklearn-onnx/pull/1036)
* skl2onnx works with onnx==1.15.0,
  [#1034](https://github.com/onnx/sklearn-onnx/pull/1034)
* fix OneHotEncoder when categories indices to drop are not None
  [#1028](https://github.com/onnx/sklearn-onnx/pull/1028)
* fix converter for AdaBoost estimators in scikit-learn==1.3.1
  [#1027](https://github.com/onnx/sklearn-onnx/pull/1027)
* add function 'add_onnx_graph' to insert onnx graph coming from other converting,  
  libraries within the converter mapped to a custom estimator
  [#1023](https://github.com/onnx/sklearn-onnx/pull/1023),
  [#1024](https://github.com/onnx/sklearn-onnx/pull/1024)
* add option 'language' to converters of CountVectorizer, TfIdfVectorizer
  [#1020](https://github.com/onnx/sklearn-onnx/pull/1020)
