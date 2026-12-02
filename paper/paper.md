---
title: 'FiberTypeQC: auditable fiber typing with quality control and guided review for skeletal muscle immunofluorescence'
tags:
  - Python
  - skeletal muscle
  - fiber typing
  - image analysis
  - microscopy
  - quality control
  - napari
authors:
  - name: James R. Conner
    orcid: 0000-0002-8886-1475
    affiliation: 1
  - name: Louis M. Kunkel
    orcid: 0000-0001-6126-0242
    affiliation: "1, 2"
  - name: Felipe de Souza Leite
    orcid: 0000-0003-2493-8872
    affiliation: "1, 3"
affiliations:
  - name: Division of Genetics and Genomics, Boston Children's Hospital, Boston, MA, United States
    index: 1
  - name: The Manton Center for Orphan Disease Research, Boston Children's Hospital, Boston, MA, United States
    index: 2
  - name: Department of Pediatrics, Harvard Medical School, Boston, MA, United States
    index: 3
date: 1 December 2026
bibliography: paper.bib
---

# Summary

FiberTypeQC is an open-source Python workflow for skeletal muscle immunofluorescence analysis that
combines Cellpose segmentation [@Stringer2021Cellpose; @Stringer2025Cellpose3], fiber-type
classification with panel-specific scikit-learn [@Pedregosa2011sklearn] models, morphometry, and
guided quality-control review in a napari [@napari] interface. Automated predictions and reviewer
corrections are kept side by side, and finalized per-fiber and cohort-level tables and an HTML
report record which is which. Researchers whose staining panel has no released model can build one
from blind reference labels and adopt it through an explicit, reversible step. The aim is
high-throughput fiber typing without sacrificing human oversight or traceability. The software is
archived on Zenodo [@Conner2026FiberTypeQC].

# Statement of need

Skeletal muscle fiber typing is widely used to study muscle physiology, disease, and regeneration.
Traditional approaches require substantial manual intervention or user-selected fluorescence
thresholds, and differences in staining intensity, image quality, and threshold selection
complicate comparisons between experimental cohorts.

FiberTypeQC originated from the need to analyze large collections of muscle sections without
inspecting every fiber; one internal analysis involved approximately 200,000 fibers. Automation
reduced this workload but introduced a different problem: classifiers could produce plausible
predictions on images whose staining differed from their training data.

Type IIx illustrates the difficulty. In commonly used staining panels, IIx is inferred from the
absence of other myosin heavy-chain signals. A weakly stained IIa or IIb fiber may therefore
resemble an IIx fiber, despite representing a different biological phenotype.

The challenge is therefore not only automating classification but identifying where it may be
unreliable, directing expert attention there, and recording what the expert changed. FiberTypeQC
is intended for muscle laboratories analyzing cohorts too large for exhaustive manual typing, and
for the computational staff who support them.

# State of the field

Muscle-specific tools including MyoSight [@Babcock2020MyoSight], Myosoft
[@EncarnacionRivera2020Myosoft], MuscleJ [@MayeufLouchart2018MuscleJ], MuscleJ2
[@Danckaert2023MuscleJ2], QuantiMus [@Kastenschmidt2019QuantiMus], and FiNuTyper
[@Lundquist2023FiNuTyper] provide automated or semi-automated segmentation, fiber typing,
morphometry, and related measurements. General-purpose platforms such as QuPath [@Bankhead2017QuPath] and ilastik [@Berg2019ilastik]
support segmentation, feature extraction, interactive classification, and model training.

FiberTypeQC contributes a muscle-specific analysis system in which three properties are enforced by
the software rather than left to laboratory convention. First, defined quality-control criteria
prioritize potentially problematic fibers and sections for expert review, each with a visible
reason, and reviewer decisions are stored beside, never over, model predictions. Second,
researchers can build a classifier for a panel that has none, checked on animals set aside before
labelling, or improve an existing one from review corrections; either way, candidates are judged
by criteria fixed in a versioned recipe, and the model changes only through explicit, recorded,
reversible promotion. Third, provenance carries from model identity and input digests to the
source of every finalized fiber-type decision. FiberTypeQC builds on established components and
introduces no new segmentation or classification algorithms.

We built a new tool rather than extending an existing one because these properties require owning
the data path from prediction through review to finalized tables across a whole project. Existing
muscle tools center on measuring images, and general-purpose platforms leave conventions for
corrections, model compatibility, and cohort aggregation to each laboratory. The cost is less
flexibility than a general-purpose platform; the benefit is safeguards that apply by default.

# Software design

\autoref{fig:workflow} summarizes the workflow.

![FiberTypeQC workflow. Top: the analysis of one demonstration section, from the raw stain image through Cellpose outlines, per-fiber IIa and IIb measurements, the model's calls, QC flags, and staged review to the animal's composition before and after review; every image and data point is the demonstration's own output. Bottom: building a model for a panel without one, checked on test animals set aside before labelling, and improving a model from review corrections, compared with the current model on those labels. Both change the project's model only through explicit, reversible promotion.\label{fig:workflow}](figures/workflow.png)

**Project-level workflow.** A command-line interface runs initialization, image analysis, QC
preparation, review, finalization, and reporting on a project folder and reports the next step;
an experimental desktop launcher (\autoref{fig:gui}a) runs the same commands, so results do not
depend on the interface. Staging adds workflow management but keeps the analysis state and outstanding review
explicit across a cohort. Batch processing has been run in Slurm [@Yoo2003Slurm] jobs and review
in Open OnDemand [@Hudak2018OnDemand] remote desktops.

**Interpretable feature-based classification.** Cellpose segments fibers from the laminin
channel; fiber typing uses conventional supervised models (logistic regression, random forests,
gradient boosting) trained on explicit fluorescence measurements such as intensity percentiles,
high-signal coverage, and signal-to-noise summaries for each marker. Compared with an end-to-end
neural-network classifier, this lets researchers inspect the measurements behind an ambiguous
prediction, investigate staining-related failures, and train models from the modest number of
labels a laboratory can collect. The tradeoff is dependence on feature quality and staining
consistency; interpretable inputs do not guarantee accurate predictions.

**Panel-specific models.** A model is associated with a declared staining panel, feature schema,
and extraction settings, and is identified by a SHA-256 digest; incompatible configurations are
rejected rather than assumed to transfer. This limits immediate generality but reduces the risk
of silently applying a model to unsuitable data. Where a released model infers IIx by exclusion,
the output labels it as inferred.

**Quality-control triage.** Defined image- and fiber-level criteria, including classification
uncertainty, staining characteristics, and segmentation-related features, flag potentially
problematic observations and order the review queue; each flagged fiber is shown with its reason.
Flags do not invalidate measurements, and unflagged predictions are not guaranteed to be correct;
how efficiently the criteria capture classification errors, compared with random review, has not
yet been measured.

**Non-destructive, staged review.** The napari window (\autoref{fig:review}a) works one stage at a
time: a verdict on each section (accept it, draw areas to leave out, or leave it out), then the
flagged fibers in priority order, with any other fiber available by clicking it, then
finalization. Section and area verdicts use the same exclusion records that finalization already
applies, so the simpler window adds no second data path. Decisions are kept, separately from
predictions, in review state and an append-only event log, and input digests prevent them from
being silently applied to changed masks or measurements. This costs more bookkeeping than editing
a results table but keeps human interventions distinguishable from model outputs.

**Building a model for a new panel.** A project can start without a model, with fibers segmented
and measured but unclassified. Before any labels exist, some animals are set aside for testing. A
reviewer then labels a random sample of fibers blind, so labels cannot be steered by a model's
answer or by hand-picking. Candidates are compared by leave-one-animal-out validation on the
training animals against a majority-class baseline (\autoref{fig:gui}b), under criteria fixed in
a recipe before training. The recommended candidate is then evaluated on the test animals, which take no part in
training or selection; adopting it is an explicit promotion, recorded and exactly reversible.
Classes follow the panel's stains: a fiber negative for every measured myosin marker is labelled
marker-negative (for example IIa$^{-}$/IIb$^{-}$), not IIx, because absence of staining implies a
fiber identity only under assumptions that a released model declares. Building requires up-front
labelling, but researchers are no longer limited to the panels for which models are distributed.

![Building a model in the experimental project launcher, on the model-builder demonstration. (a) The launcher after a build: each step's state, read from the project's files, with checking the recommended model on the test animals as the next step and applying it after that. (b) Build results: blind label counts against the recipe's minimums, and candidates compared by leave-one-animal-out validation with a majority-class baseline; these scores compare candidates and are not an accuracy estimate.\label{fig:gui}](figures/gui_panels.png)

**Controlled model improvement.** For a panel that already has a model, candidates retrained from
reviewed corrections are compared with the current model by leave-one-animal-out validation on
those labels, under a promotion rule in a versioned recipe. Reviewed fibers are selected by the QC
queue and the reviewer, mostly hard cases, so this comparison guides model choice but is not an
unbiased accuracy estimate; blind reference labels are kept separately for that purpose.
Promotion is again explicit and reversible.

**Finalized outputs.** Finalization writes new tables; each fiber keeps its model prediction and
morphometry (area, Feret diameters) beside its final type, whose source is recorded as
`predicted`, `reviewed`, `excluded`, or `unresolved`. A reviewed class the project's model cannot
produce is refused rather than finalized. Summary tables report counts, composition, and fiber
size per image, animal, region of interest, and cohort, with exclusions counted by reason. A
self-contained HTML report (\autoref{fig:review}b) records the model, code revision, and
final-table digest and compares predicted with finalized composition. Every fiber-type call traces
to the model or a reviewer, and measurements to the recorded run settings and code version.

**Verification and reproducibility.** Continuous integration checks supported commands,
repository boundaries, and synthetic reference analyses; a locked environment defines
dependencies. On the public demonstration images, batch outputs from a Linux cluster (NVIDIA GPU)
agreed with a macOS reference (Apple GPU) within snapshot tolerances: fiber counts differed by at
most 0.36% and fiber-type proportions by at most 0.29 percentage points per section. These checks
concern computational reproducibility, not biological validity.

# Research impact statement

FiberTypeQC is used in an active skeletal muscle research laboratory for mouse tibialis anterior
and quadriceps studies, from segmentation through QC review to cohort-level outputs; the two
released models correspond to these staining panels. This establishes research-scale operation,
not classification performance.

FiberTypeQC has also been applied retrospectively to imaging data from published JAG1 muscle
research [@deSouzaLeite2025JAG1], comparing its morphometric and fiber-typing outputs with an
established threshold-based analysis. It informed the emphasis on explicit quality control and
review and is not presented as evidence of superior accuracy.

Two public demonstrations distributed with the release run end to end: four fields from images to
a reviewed cohort report, and a model-builder project taken from blind labels through building,
test evaluation, promotion, and exact rollback.

A researcher at the same institution who is not an author installed FiberTypeQC and ran both
demonstrations in the graphical launcher; their feedback informed usability changes, such as
numbering image channels from one as microscope software does. This was a usability test, not
research adoption. Validation across laboratories and staining conditions remains future work.

![Review and its result, on the public demonstration. (a) The staged review window: fibers are outlined in the color of their current call over the raw stain channels; the panel shows the review stage, why the current fiber was flagged, and the decision controls. (b) The cohort HTML report: provenance, and each animal's composition before and after one reviewer's example review.\label{fig:review}](figures/review_window.png)

# AI usage disclosure

Generative AI tools were used during the development of FiberTypeQC and preparation of this
manuscript. These included OpenAI ChatGPT (GPT-6 Astra), OpenAI Codex (GPT-5.6 Sol, Terra, and
Luna), and Anthropic Claude Code (Claude Opus 5.5). Assistance included software implementation,
refactoring, debugging, test development, documentation, and manuscript drafting and editing.

James R. Conner directed the scientific objectives, software architecture, analytical workflows,
and development priorities, and retained responsibility for core design decisions. AI-assisted
contributions were reviewed, revised, and validated through code inspection, automated testing,
and application to research data. The authors take responsibility for the accuracy, originality,
and integrity of the software and manuscript.

# Acknowledgements

This work was supported by a Muscular Dystrophy Association award to F.d.S.L. (award 1291397;
https://doi.org/10.55762/MDA.1291397.pc.gr.198128) and a Tools-To-Therapies (T^3^) grant to
F.d.S.L. and L.M.K. from the Manton Center for Orphan Disease Research. The funders had no role in
the design, development, or reporting of the software. We thank Vivienne Zhao for testing
FiberTypeQC. The demonstration images are from mice studied under a protocol approved by the Boston
Children's Hospital Institutional Animal Care and Use Committee (protocol 02345).
L.M.K. serves on the scientific advisory boards of Dyne, Myofinity, Cellular Intelligence, and
Elenae Therapeutics, and consults for Advertent Biotherapeutics and PeterBio. The other authors
declare no competing interests.

# References
