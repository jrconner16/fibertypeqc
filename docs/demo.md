# Demo: four cropped fields, start to report

A small worked example of the whole workflow: segment and type four images, review flagged fibers
in napari, finalize, and open the cohort report. It takes a few minutes on a laptop. A second
download shows the model builder on fourteen fields with no model to start from
([Build a model](#build-a-model-no-model-to-start-from)).

The data are four cropped fields (1024 × 1024 px) from tibialis anterior sections of mdx mice, two
at 1 month and two at 12 months, stained for Type IIb, Type IIa, and laminin. Type IIx is inferred
from the absence of IIa and IIb signal. The demo illustrates the software; its numbers are not
study results, and the model has not been validated on a random hold-out sample
([model card](model_cards/ta_three_class_logistic_v1.md)).

**Source and licence.** The images were acquired in the FiberTypeQC authors' laboratory and are
shared with permission for demonstrating and testing FiberTypeQC. The mice were studied under a
protocol approved by the Boston Children's Hospital Institutional Animal Care and Use Committee
(protocol 02345). They are cropped and renamed
(`demo_section_a`..`d`). The demo images and the files in
`fibertypeqc_demo.zip` are released under the
[Creative Commons Attribution 4.0 licence (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/);
the FiberTypeQC code is MIT-licensed.

## 1. Get the demo files

From the [releases page](https://github.com/jrconner16/fibertypeqc/releases) download
`fibertypeqc_demo.zip` and `ta_three_class_logistic_v1.joblib`. Unzip, and put the model file
inside the unzipped folder:

```text
fibertypeqc_demo/
  ta_three_class_logistic_v1.joblib   # the model you downloaded
  images/                             # demo_section_a..d.tif
  demo_project/                       # ready to run
  demo_project_completed/             # already run, reviewed, and finalized
```

`demo_project/fibertypeqc_project.yaml` already points at the images, the three-marker panel, and
the model file, and `samples.csv` already assigns each image to a mouse and an age group.

## 2. Run

From the FiberTypeQC repository (after `uv sync --frozen`):

```bash
uv run python -m fibertypeqc status  path/to/fibertypeqc_demo/demo_project
uv run python -m fibertypeqc run     path/to/fibertypeqc_demo/demo_project
uv run python -m fibertypeqc prepare path/to/fibertypeqc_demo/demo_project
```

`run` segments fibers with Cellpose and types them; `prepare` computes QC and builds the review
project. `status` tells you the next command at any point.

Check your run against the reference that ships with the demo:

```bash
uv run python -m fibertypeqc snapshot path/to/fibertypeqc_demo/demo_project --check
```

Identical masks must give identical fiber calls. If Cellpose segments slightly differently on your
machine, the check falls back to comparing fiber counts and class proportions within a tolerance.

## 3. Review

```bash
uv run python -m fibertypeqc review path/to/fibertypeqc_demo/demo_project
```

The review panel on the right opens on the **Section** stage (a verdict for the section on
screen). Open **Fibers** and choose **Review flagged fibers**, or click any fiber in the image.
Each fiber is outlined in the color of its current call
(IIa green, IIb magenta, IIx orange), over the raw stain channels. Keys: `K` keep the model call,
`2`/`3`/`4` = IIa/IIb/IIx, `X` exclude, Left/Right to move, `U` undo. Decisions save as you go.

![The review workspace on a demo field: fibers outlined by their current call over the raw stain channels](images/demo_review_workspace.png)

*The review workspace on `demo_section_a`. Panel layout may differ slightly between versions.*

Fibers cut off by the image edge are not queued: you cannot judge a fiber you cannot see whole.
Because these are cropped fields, the demo project also sets `exclude_image_border_fibers: true`,
which leaves those fibers out of the results (off by default for whole sections).

## 4. Finalize and read the report

Open the **Finish** stage of the review panel and click **Finalize and build report**, or run:

```bash
uv run python -m fibertypeqc finalize path/to/fibertypeqc_demo/demo_project
```

This writes finalized fiber tables to `final/`, summary tables to `results/`, and
`results/cohort_report.html`. Model calls are never overwritten: each fiber keeps its prediction
beside `final_type` and `value_source` (`predicted`, `reviewed`, `excluded`, `unresolved`).

## What a finished project looks like

`demo_project_completed/` is the same project after an example review of the flagged fibers
(477 decisions). Open `demo_project_completed/results/cohort_report.html`, or load the review to
see the decisions:

```bash
uv run python -m fibertypeqc review path/to/fibertypeqc_demo/demo_project_completed
```

Its mouse-level summary (percent of resolved fibers, IIb / IIa / IIx):

| Mouse | Age | Fibers | Excluded | Reviewed | Model calls | After review |
|---|---|---|---|---|---|---|
| demo_mouse_1 | 1 month | 334 | 61 | 102 | 64 / 11 / 26 | 72 / 12 / 16 |
| demo_mouse_2 | 1 month | 531 | 72 | 182 | 46 / 9 / 45 | 51 / 11 / 38 |
| demo_mouse_3 | 12 months | 550 | 70 | 55 | 74 / 1 / 26 | 72 / 1 / 26 |
| demo_mouse_4 | 12 months | 560 | 55 | 66 | 45 / 14 / 42 | 44 / 14 / 42 |

Nearly all exclusions are fibers cut off by the crop edge. Your own review will differ where your
judgment does; the IIb/IIx split in particular depends on the absence of stain and is partly
subjective.

**Correction (from the v0.5.2 download).** The example review had recorded one fiber
(`demo_section_b`, fiber 39) as Type I, a class this three-class panel cannot produce; an older
review window offered every class. That fiber is now marked uncertain, so it is unresolved rather
than given a class, and demo_mouse_2 has 182 reviewed fibers instead of 183. The earlier
decisions remain in `review/review/review_events.csv`. The correction was made with
`uv run python -m scripts.mark_fiber_uncertain demo_project_completed/review/project.yaml
demo_section_b 39 --reason unsupported_class_type_i_on_ta_panel`, then `finalize`. Finalization
now refuses such a class instead of using it.

## Build a model (no model to start from)

The second download, `fibertypeqc_builder_demo.zip`, shows the model builder: a panel with no
model, blind labels, and a model built, checked, and applied from them. It uses the same stain
panel (Type IIb, Type IIa, laminin) and needs no model file.

The data are fourteen cropped fields (1024 × 1024 px) from tibialis anterior sections of seven mdx
mice, two fields per mouse, at 1, 4, and 12 months, from the same source and under the same licence
as the main demo (CC BY 4.0). The fields were placed by rule, not by eye: in each section the window
with the most tissue, then the window elsewhere in the section with the most Type IIa signal. Class
proportions here therefore do not represent whole muscles. These mice were not in the training data
of the released TA model.

```text
fibertypeqc_builder_demo/
  images/            # builder_section_01..14.tif
  builder_project/   # model: none; segmented, measured, test mice set aside, 731 blind labels
```

The project is already segmented and measured, two of its seven mice are set aside as test mice
(`evaluation_roles.csv`), and it holds 731 blind labels by one reviewer
(`review/reference/reviewer_1/`), all from the random sample: 50 fibers in each section (81 in
one). Because the labels
belong to these exact fiber masks, do not run `run` again on this project.

```bash
P=path/to/fibertypeqc_builder_demo/builder_project
uv run python -m fibertypeqc status   $P            # model none; classes iia, iib, negative
uv run python -m fibertypeqc build    $P            # candidates, scored leave-one-mouse-out
uv run python -m fibertypeqc evaluate $P logistic   # the recommended one, on the test mice
uv run python -m fibertypeqc promote  $P logistic   # apply it: every fiber is typed
uv run python -m fibertypeqc promote  $P --rollback # back to no model, exactly
```

Or open the project in the launcher (`uv run python -m fibertypeqc app $P`) and use **Build**,
**Check on test mice…**, and **Apply…**; **More → Undo the last model change…** goes back.

What to expect: `build` recommends `logistic` (median per-mouse macro-F1 about 0.85 on the training
mice, against 0.23 for always guessing the most common class). On the two test mice its IIb recall
is below the 0.70 bar that `build` uses, and `evaluate` and the launcher say so; the usual
confusion is IIb against IIa⁻/IIb⁻, where the call depends on the absence of stain. A warning does
not block applying the model. With no IIx stain, the builder labels those fibers by what is
absent (IIa⁻/IIb⁻) rather than as inferred IIx. These numbers come from one reviewer on fourteen
small fields and illustrate the workflow; they are not an accuracy estimate.

To add labels of your own, open blind labelling under a new name
(`uv run python -m fibertypeqc review $P --blind --reviewer YOUR_NAME`), then build again. The
builder pools every reviewer's labels; a fiber that two reviewers labelled differently is left out
of training and counted as a reviewer conflict, and
`uv run python -m fibertypeqc reference $P` reports the reviewers' agreement.
