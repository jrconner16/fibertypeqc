# Output Schema

FiberTypeQC writes one output folder per image.

## Main Files

- `*_cellpose_labels.tif`: integer label mask; `0` is background.
- `*_fibers.csv`: one row per segmented fiber.
- `*_feature_diagnostics.csv`: optional model-development/debugging table written only when
  `--export-diagnostics` is enabled. The same schema is built internally for semantic candidate
  inference even when the file is not retained.
- `*_model_predictions.csv`: raw predictions from a manifest-declared `multiplanel_features.v1`
  model. For `fiber_identity` models the same predictions also become the calls in `*_fibers.csv`
  (`classification_method = semantic_model`); other tasks remain sidecar-only.
- `*_summary.csv`: one row with image-level processing settings, counts, QC metrics, and summaries.
  Class proportions are reported as `prop_<class>`, `ci95_low_<class>`, and `ci95_high_<class>` for
  each class the model outputs (e.g. `iia`, `iib`, `iix`); rule-only runs keep the legacy
  `type1`/`type2`/`mixed`/`unknown` classes. QC metrics include `uncertainty_rate`,
  `residual_rate`, and `residual_target_class`.
- `*_run.json`: versioned run provenance and stage fingerprints used for compatible fiber-label
  reuse.
- `*_result_bundle.json`: portable, versioned index of the artifacts retained for the image.
- `*_result_report.html`: self-contained results/QC summary with portable artifact links and the
  recommended review or configuration action.
- `*_preflight_qc.json`: versioned input/config/model compatibility checks written before expensive
  processing whenever an output directory can be created.
- `*_postrun_qc.json`: versioned segmentation/typing QC checks and recommended next action.
- `*_fibers_manual_review.csv`: manual review table written by the Napari review UI.
- `*_weak_labels.csv`: fibers prioritized for review.
- `batch_summary.csv`: batch-level status table from `scripts.run_batch`.

When a DAPI channel is configured, the pipeline also writes a `nuclear/` subdirectory containing:

- `*_nuclei_labels.tif`: integer nuclear segmentation labels;
- `*_nuclei.csv`: per-nucleus geometry and conservative fiber-association status;
- `*_nucleus_fiber_links.csv`: assigned nucleus-to-fiber links;
- `*_fiber_nuclei.csv`: per fiber, the nuclei inside it and how many are central;
- `*_nuclear_run.json`: nuclear settings, runtime/reuse status, outputs, and terminology.

Nuclei are placed as central, peripheral, interstitial, or ambiguous
([definitions](result_bundle_schema.md)); these are positions, not cell identities.

## Result Bundle

`*_result_bundle.json` uses schema version `fibertypeqc.result_bundle.v1`. It is written after
`--retain-mode` cleanup and therefore indexes only files that are present. Artifact paths are POSIX
paths relative to the per-image output directory; private or machine-specific absolute paths are
not recorded.

Top-level fields are:

- `schema_version`: `fibertypeqc.result_bundle.v1`;
- `image_id`: the normalized input-image stem;
- `retain_mode`: `full`, `tables`, or `summary`;
- `artifacts`: mapping from a stable artifact name to its descriptor.

Each descriptor contains `path`, `kind`, `media_type`, `cardinality`, `join_keys`, and `domains`.
The initial stable artifact names are:

- fiber outputs: `fiber_labels`, `fiber_table`, `feature_diagnostics`, and
  `fiber_identity_predictions`;
- run-level outputs: `image_summary`, `preflight_qc`, `postrun_qc`, `run_provenance`, and
  `html_report`;
- optional DAPI outputs: `nuclei_labels`, `nuclei_table`, `nucleus_fiber_associations`,
  `fiber_nuclei_summary`, and `nuclear_provenance`.

When an eMHC channel is configured, retained semantic diagnostics advertise the additional
`regeneration` domain. This indicates that eMHC measurements are present; it does not constitute an
automatic regeneration call. Likewise, the `nuclei` and `association` domains describe structural
outputs, not nuclear pathology.

The complete external-consumer contract—including required fields, artifact presence rules,
cardinalities, and joins—is documented in
[Result Bundle Schema v1](result_bundle_schema.md).

## HTML Results/QC Report

Every successful pipeline run writes `*_result_report.html` and indexes it as `html_report` in the
result bundle. The report uses inline CSS and requires no network connection, JavaScript, or
external assets. It summarizes safe image-level metrics, declared domains, QC checks, artifact
availability, and limited provenance; it deliberately omits the source-image path.

The highlighted action is selected from the highest-severity readable preflight or post-run QC
report. Stable action codes remain visible alongside plain-language guidance. For example, a clean
run directs the user to manual review, while warnings can direct the user to inspect segmentation,
confirm pixel scale, or verify channel mapping/crosstalk.

To regenerate a report from an existing bundle:

```bash
uv run python -m scripts.generate_result_report \
  --bundle outputs/run/image_name/image_name_result_bundle.json
```

Artifact links are relative to the report directory. Moving the complete per-image output folder
preserves those links.

## QC Artifacts

Both QC JSON files use schema version `fibertypeqc.qc.v2` and contain:

- `stage`: `preflight` or `postrun`;
- `overall_status`: `pass`, `warn`, or `fail`;
- `recommended_next_action`: a stable machine-readable action name;
- `checks`: ordered checks with stable `code`, `status` (`pass`, `warn`, `fail`, or
  `not_applicable`), explanatory `message`, `next_action`, and optional measurements.
  `not_applicable` marks a check that does not apply to the run, such as classification checks
  for a project without a model; it never changes `overall_status`;
- `context`: input, panel, model, or generated-artifact context relevant to the stage.

Stable preflight codes are:

- `preflight.arguments_valid`;
- `preflight.channel_config_valid` and `preflight.channel_config_warning`;
- `preflight.typing_flags_overridden` (warning; typing flags replaced by the `--sensitivity` profile);
- `preflight.model_artifact_valid`;
- `preflight.input_readable`;
- `preflight.panel_compatible`;
- `preflight.requested_domains_supported`;
- `preflight.model_panel_compatible`;
- `preflight.pixel_size_available`.

Stable post-run codes are:

- `postrun.fiber_count`;
- `postrun.uncertainty_rate`: fraction of fibers flagged `needs_review` (below the model
  confidence/margin thresholds) or called `uncertain`/`unresolved`, regardless of class;
- `postrun.classification`: replaces `postrun.uncertainty_rate` for a run without a model
  (`--no-model`); always `not_applicable`. In such runs `preflight.model_artifact_valid` and
  `preflight.model_panel_compatible` are also `not_applicable`;
- `postrun.residual_rate`: present only when the panel enables residual inference. Fraction of fibers
  assigned the residual (inferred-by-absence) class, e.g. IIx when I/IIa/IIb are all negative. A high
  value can indicate weak or failed marker staining. It is informational (`pass`) unless
  `--qc-max-residual-rate` is set for a calibrated panel;
- `postrun.median_area`;
- `postrun.marker_correlation`.

The post-run report exposes the existing CLI QC thresholds; it does not introduce new exclusion or
classification policy. A warning never silently removes fibers. Its next action directs the user to
inspect segmentation, confirm channels/pixel scale, or proceed to manual review. Preflight failures
are recorded before processing when the command supplies enough information to create the output
directory; argument-parser failures and an unwritable output directory cannot produce an artifact.

## Fiber Table Columns

Core columns:

- `label`: segmentation label ID.
- `area`: raw label area in pixels.
- `area_um2`: raw label area in square microns when image pixel-size metadata is available.
- `feret_max_px`, `feret_min_px`: maximum and minimum Feret diameters in pixel units.
- `feret_max_um`, `feret_min_um`: Feret diameters in microns when pixel-size metadata is available.
- `area_erode_<N>px`: area after inward label erosion by `N` pixels, when requested.
- `area_erode_<N>px_um2`: eroded area in square microns when pixel-size metadata is available.

The stable `*_fibers.csv` is the conservative biological/review output. Experimental modeling
features are intentionally kept out of this table by default.

Typing features:

- `type1_mean`, `type1_p75`, `type1_p90`, `type1_pctl`, `type1_coverage`: IIb channel features.
- `type2_mean`, `type2_p75`, `type2_p90`, `type2_pctl`, `type2_coverage`: IIa channel features.
- `typing_interior_area`: pixels used for typing after `typing_erode_px`.
- `typing_erode_px`: inward erosion used for typing features.
- `typing_preprocess`: typing channel preprocessing mode.

Classification columns:

- `fiber_type`: predicted class when the selected panel supports that call; diagnostics-only
  panels use `unknown`.
- `fiber_type_source`: provenance for the current call. In `v0.2` this is one of
  `direct_marker`, `hybrid_marker`, `residual_inference`, or `model_prediction`.
- `available_markers`: pipe-delimited marker channels available for that run, for
  example `iib|iia` or `iib|iia|i|iix`.
- `classification_method`: classifier/rule source; `semantic_model` when a manifest-declared
  semantic model made the calls. Its probabilities appear as one `prob_<class>` column per model
  class, with `model_confidence` (top probability), `model_margin` (top minus second), and
  `needs_review` (below `--model-confidence-threshold` or `--model-margin-threshold`).
- `prob_iib`, `prob_iia`, `prob_iix`: model class probabilities when available.
- `model_confidence`: highest model probability.
- `model_margin`: gap between the highest and second-highest probabilities.
- `needs_review`: `True` when confidence or margin thresholds flag the fiber.
- `typing_signal_qc_flags`: signal/model consistency flags separated by `|`.
- `classifier_path`: classifier file used for the run.

## Optional Diagnostics Table

When `--export-diagnostics` is enabled, FiberTypeQC also writes `*_feature_diagnostics.csv`.

This file is intended for model-development/debugging work, not for stable biological reporting.
It may include:

- stable metadata columns such as `label`, `fiber_type`, `fiber_type_source`, and `needs_review`;
- the frozen alpha baseline model features;
- experimental coverage/SNR/extra-marker features used for diagnostics.

Semantic marker columns use names such as `type_i.mean`, `type_iix.coverage_high`, and
`emhc.snr_mean`, and advertise `feature_schema_version=multiplanel_features.v1`. eMHC is a measured
marker here; no automatic positive/negative regeneration status is added to the stable fiber table.

When a compatible semantic model manifest is supplied, the model sidecar contains `label`,
`model_prediction`, `model_id`, `task`, and any available `prob_<class>` columns.

This optional file does not change classifier predictions or expand the stable `*_fibers.csv`
schema by default.

## Review Table Columns

The Napari review UI writes:

- `fiber_id`: fiber label ID.
- `corrected_type`: manual label, normalized during merge.
- `emhc_manual_label`: separate `positive`, `negative`, or `uncertain` eMHC assessment when
  reviewed; it does not replace `corrected_type`.
- `is_uncertain`: reviewer marked uncertain.
- `is_hybrid`: reviewer marked hybrid.
- `is_excluded`: reviewer excluded the fiber.
- `label_source`: `manual_gold` for manually corrected labels.

## Merged Review Columns

`scripts.merge_reviewed_labels` preserves the original fiber columns and adds:

- `fiber_id`: integer fiber ID used for merge.
- `predicted_type`: original automatic prediction.
- `predicted_internal_type`: internal prediction label.
- `predicted_biological_type`: display/biological label mapping.
- `final_type`: prediction replaced by manual correction, uncertainty, hybrid, or exclusion status.
- `emhc_manual_label`: the separately preserved manual eMHC assessment.

## Finalized Review Outputs

`scripts.finalize_review_project` writes, per image, `<image_id>_fibers_finalized.csv`: the
original fiber-table columns unchanged, prefixed by `image_id`, `mouse_id`, `section_id`,
`source_file`, and `source_folder` (the original image's file name and the name of its folder, not
the full path; for a scene exported from a multi-scene CZI, the CZI), plus:

- `final_type`: the analysis value; empty when excluded or unresolved.
- `value_source`: `predicted`, `reviewed`, `excluded`, or `unresolved`.
- `exclusion_reason`: e.g. `image:fiber_typing:excluded`, `section_not_selected`,
  `region:<action>:<region_id>`, `outside_analysis_roi`, `fiber_review`, `edge_of_image`
  (only with the opt-in `exclude_image_border_fibers` project setting).
- `review_status`, `reviewer`, `decided_at`: the fiber-level decision, when one exists.
- `flagged_unreviewed`: flagged by the model (`needs_review`) but not reviewed.
- `roi_name`, `roi_role`, `roi_status`: analysis-ROI membership by fiber centroid
  (`assigned`, `outside`, `boundary`, or `ambiguous`).
- With a DAPI channel (nuclear stage): `nuclei_count`, `central_nuclei_count`,
  `peripheral_nuclei_count` (nuclei inside the fiber), and `centrally_nucleated` (at least one
  central nucleus). Absent without nuclear outputs.

`final_fiber_table.csv` stacks all images. With nuclear outputs, `nuclei_counts.csv` gives per image
`n_nuclei_central`, `n_nuclei_peripheral`, `n_nuclei_interstitial`, and `n_nuclei_ambiguous` over the
whole image (images excluded as a whole are left out). Position definitions:
[result_bundle_schema.md](result_bundle_schema.md). `finalization_manifest.json`
(`fibertypeqc.finalization.v1`) records input digests, verification status (`verified` when the
review session recorded input fingerprints), versions, the policies applied, per-source counts,
and warnings.

## Result Tables

`scripts.summarize_results` writes one row per image (`image_summary.csv`), per mouse
(`mouse_summary.csv`, fibers pooled across sections), per image and analysis ROI
(`roi_summary.csv`), and long-format cohort statistics (`cohort_summary.csv`: condition columns,
`fiber_class`, `view` = `final` or `predicted`, `n_mice`, `mean_proportion`, `sd_proportion`).
Image rows name their `source_file` and `source_folder`; mouse rows list every distinct
`source_files` and `source_folders` (`; `-joined), so results stay traceable to the images even
when mouse IDs are arbitrary. They are absent when summarizing finalized tables from older versions.

Per-row columns include `n_fibers_total`, `n_excluded` (and `n_excluded_image|section|region|
outside_analysis_roi|fiber_review|edge_of_image`), `n_analysis`, `n_resolved`, `n_unresolved`,
`unresolved_share`, `n_reviewed`, `n_corrected`, `n_flagged_unreviewed`, and per class
`n_final_<class>`, `prop_final_<class>` (over resolved fibers), `prop_predicted_<class>` (over
analysis fibers), plus median morphology (`median_area`, `median_area_um2`, `median_feret_*`,
overall and per final class) when present.

With nuclear outputs, image and mouse rows add `n_fibers_nuclei_measured`, `n_centrally_nucleated`,
`prop_centrally_nucleated` (over analysis fibers with nuclear data), `prop_centrally_nucleated_<class>`
(over resolved fibers of that final class), `mean_nuclei_per_fiber`, and the four `n_nuclei_<position>`
counts; with conditions, `nuclear_cohort_summary.csv` gives mean, SD, and n across mice of the
centrally nucleated proportion (`fiber_class` = `all` or a class). The report adds a Nuclei section.
The central cut-off (halfway from edge to centre) has not been checked against manual counts.

With morphology columns, `fiber_measurements.csv` has one row per analysis fiber: `image_id`,
`mouse_id`, `section_id`, the condition columns, `value_source`, `final_class` (empty when
unresolved), minimum Feret diameter and area (`feret_min_um` and `area_um2`, or `feret_min_px` and
`area` in pixels when pixel size is unknown), and with nuclear outputs `nuclei_count` and
`centrally_nucleated`. `fiber_morphology_summary.csv` is long format: `level` (`section`, `mouse`,
or `group`, fibers pooled), `unit` (image ID, mouse ID, or `key=value` condition label), the
condition columns, `measure`, `fiber_class` (`all` or a class), `n_mice`, `n_fibers`, `median`, and
the 50% (`q25`, `q75`) and 95% (`q025`, `q975`) intervals. Morphology is over resolved fibers, so
mouse medians equal `median_*` in `mouse_summary.csv`; nuclei per fiber is over analysis fibers
with nuclear data, and per class over resolved fibers of that class. The report draws these as
fiber counts, half-eye plots (density, median, intervals) per section, mouse, and group, optionally
by final fiber type, and the share of fibers with 0–4+ nuclei. Groups pool fibers; for statistics,
use one value per mouse.

`results_manifest.json`
(`fibertypeqc.results.v1`) records definitions, class order, input and table digests, and the
finalization manifest. For a model made with `build`, it also records `class_labels`, the panel's
name for a class (for example `negative` → `I⁻/IIa⁻`: negative for every measured myosin marker,
never IIx or IIb); the cohort report uses these names. The key is absent otherwise.

## Batch Summary Columns

`batch_summary.csv` includes:

- `image_name`: image ID (manifest `image_id`, or the file stem); per-image outputs use this name.
- `status`: `success`, `failed`, `timeout`, `error`, or `scene_export_failed`.
- `error`: failure message when applicable.
- `fiber_count`: number of segmented fibers when successful.
- `summary_path`: per-image summary CSV path.

## Project Review QC Outputs

The headless project-review QC command writes versioned `image_qc.csv`,
`fiber_qc.csv`, `nucleus_qc.csv`, and `section_selection.csv` files. Their
artifact contract, formulas, rule behavior, and schemas are documented in
the [review reference](review_reference.md#headless-review-qc-phase-2a).

The read-only cohort presentation and readiness definitions are documented in
the [review reference](review_reference.md#cohort-dashboard-phase-2b).
