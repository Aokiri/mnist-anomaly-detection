// Anomaly Detection with Autoencoders on MNIST

#set page(
  paper: "a4",
  margin: (x: 1.8cm, y: 2cm),
  numbering: "1",
  number-align: center + bottom,
)

#set text(
  font: "New Computer Modern",
  size: 10pt,
)

#set par(
  justify: true,
  leading: 0.55em,
)

#set heading(numbering: "1.")

// Figures: "Fig. 1", "Fig. 2", ...
#set figure(supplement: "Fig.")

// Tables: "Table I", "Table II", ... (Roman numerals, IEEE style)
#show figure.where(kind: table): set figure(supplement: "Table", numbering: "I")

// Figures: Caption in italic
#show figure.caption: set text(size: 9pt)

// ========== TITLE BLOCK ==========

#align(center)[
  #v(8pt)
  #text(size: 16pt, weight: "bold")[
    Anomaly Detection on MNIST Using Autoencoders
  ]
  #v(6pt)
  #text(size: 10pt)[Alan Dominguez]
  #v(2pt)
  #text(size: 9pt, fill: gray)[
    Unsupervised Learning -- Midterm Project \
    Scuola universitaria professionale della Svizzera italiana, Spring 2026
  ]
  #v(10pt)
]

// ========== ABSTRACT (full width) ==========

#align(center)[#text(weight: "bold")[Abstract]]
#v(4pt)

#block(inset: (x: 1.5cm))[
  #text(size: 9.5pt)[
    We train a fully-connected autoencoder on a subset of MNIST (digits 0--3,
  5--7, 9) and use per-sample reconstruction error as an anomaly score to
  detect digit~4. Hyperparameters are selected on a dev set that includes
  digit~8 as an anomaly proxy; digit~4 is touched exactly once during final
  evaluation. The best configuration ($d = 8$, encoder widths $(512, 128)$)
  achieves AUC = 0.9638 on the dev set and AUC = 0.9317 on the held-out
  test set, with recall = 0.8625 and F1 = 0.5780. A PCA baseline under the
  same protocol achieves AUC = 0.8165, confirming that non-linear compression
  adds meaningful signal for this task. Qualitative analysis shows that most
  false negatives share visual features with digit~9, explaining the overlap
  observed in the learned latent space.
  ]
]

#v(12pt)
#line(length: 100%, stroke: 0.5pt)
#v(8pt)

// ========== TWO-COLUMN BODY ==========

#columns(2, gutter: 14pt)[

= Introduction

A common unsupervised approach to anomaly detection is to train a model
exclusively on normal data and use reconstruction quality as a proxy for
normality: samples the model cannot reconstruct well are likely outside
the normal distribution and are flagged as anomalies @ruff2021.
Autoencoders are well suited to this setting. The encoder maps each input
to a compact latent representation; the decoder reconstructs the input
from it. A sample from an unseen class maps to a point the decoder cannot
invert accurately, producing a high reconstruction error that serves as
the anomaly score.

We apply this approach to MNIST, treating digit~4 as the anomaly class
and training only on the remaining digits. To keep the true anomaly class
unseen until final evaluation, we use digit~8 as a held-out proxy for
hyperparameter selection. We run two hyperparameter sweeps (latent
dimension and encoder width) and compare the best configuration against a
PCA baseline to assess whether non-linear compression adds signal beyond
what a linear method can capture. The latent space is examined
qualitatively via t-SNE.

The full implementation is available in the accompanying notebook
(#text(font: "New Computer Modern Mono")[src/main.ipynb]).

= Data and Experimental Setup

== Dataset and Splits

The dataset used is a course-specific variant of MNIST. It differs from
standard sources in format only: pixel values are pre-normalized to
$[0, 1]$ as float32 and labels are one-hot encoded. As a result, the
usual preprocessing steps (normalization, label extraction) are not
required and the data can be used directly after loading. We partition
samples by digit into three groups:

- *Training set (rest):* digits 0--3, 5--7, 9. Used exclusively for training.
- *Dev set:* test split of rest + test split of digit 8. Used for
  hyperparameter selection; digit 8 acts as a soft anomaly proxy.
- *Test set (4):* test split of digit 4. Touched exactly once, during
  final evaluation.

== Evaluation Protocol

The anomaly score for a sample $bold(x)$ is the mean squared reconstruction
error:

$ s(bold(x)) = 1/784 sum_(i=1)^784 (x_i - hat(x)_i)^2 $

Hyperparameters are selected by maximizing AUC on the dev set. The decision
threshold is fixed from the dev set ROC curve using Youden's J statistic
($"TPR" - "FPR"$) and applied without modification to the test set.

= Model Architecture

The autoencoder maps $bold(x) in RR^784$ to a latent vector $bold(z) in RR^d$
and back. Encoder and decoder are symmetric fully-connected networks with ReLU
activations; the decoder output uses Sigmoid to keep reconstructions in
$[0, 1]$. The model is trained to minimize MSE between input and reconstruction
on the rest partition only. Training uses the Adam optimizer with a learning rate of 1e-3, a batch size of 128, and runs for 20 epochs.

= Experiments

== Latent Dimension

We sweep $d in {2, 4, 8, 16, 32}$ with fixed encoder widths $(256, 64)$.
@tab:nz summarizes dev set AUC for each value.

// Fill in the remaining AUC values from your notebook output (results_nz).
#figure(
  table(
    columns: 6,
    stroke: none,
    inset: (x: 5pt, y: 4pt),
    align: center,
    table.hline(),
    [*$d$*],   [2],    [4],    [*8*],      [16],   [32],
    table.hline(stroke: 0.4pt),
    [*AUC*],   [0.8647],   [0.9346],   [*0.9477*], [0.9474],   [0.9276],
    table.hline(),
  ),
  caption: [Dev set AUC across latent dimensions. Best in bold.],
) <tab:nz>

The best value is $d = 8$: lower dimensions compress too aggressively and
lose structure; higher dimensions allow the model to memorize normal variation,
reducing the reconstruction gap for anomalies.

#figure(
  image("../results/figures/exp1_auc_vs_nz.png", width: 100%),
  caption: [Dev set AUC vs. latent dimension $d$.],
) <fig:nz>

== Encoder Width

With $d = 8$ fixed, we compare three encoder width configurations.
The encoder and decoder are symmetric (e.g., encoder widths $(512, 128)$
paired with decoder widths $(128, 512)$). Results are in @tab:hidden.

#figure(
  table(
    columns: 4,
    stroke: none,
    inset: (x: 5pt, y: 4pt),
    align: center,
    table.hline(),
    [*Config.*],    [(128, 32)], [(256, 64)], [*(512, 128)*],
    table.hline(stroke: 0.4pt),
    [*AUC*],        [0.9330],    [0.9477],    [*0.9638*],
    table.hline(),
  ),
  caption: [Dev set AUC across encoder width configurations. Best in bold.],
) <tab:hidden>

The widest configuration achieves the highest AUC (0.9638), suggesting that
richer intermediate representations improve reconstruction quality on normal
digits without reducing the anomaly signal.

== PCA Baseline

To assess the contribution of non-linear compression, we compare the
autoencoder against PCA under the same evaluation protocol. PCA projects
each sample onto the top $k$ principal components (computed on the training
set) and uses the reconstruction error in pixel space as the anomaly score.
@tab:pca shows the best configuration for each method.

#figure(
  table(
    columns: 3,
    stroke: none,
    inset: (x: 5pt, y: 4pt),
    align: center,
    table.hline(),
    [*Method*],     [*Best config.*],          [*AUC (dev)*],
    table.hline(stroke: 0.4pt),
    [PCA],          [$k = 16$],                [0.8165],
    [Autoencoder],  [$d = 8$, $(512, 128)$],   [*0.9638*],
    table.hline(),
  ),
  caption: [
    PCA baseline vs. best autoencoder on the dev set. Best in bold.
  ],
) <tab:pca>

The autoencoder outperforms PCA by 0.147 AUC points, consistent with
findings in @ruff2021 that non-linear methods capture structure that
linear baselines miss.

= Final Evaluation

== Threshold Selection

The decision threshold is selected on the dev set by maximizing Youden's J
on the ROC curve (@fig:roc). The selected threshold (0.024015) yields
TPR = 0.9723 and FPR = 0.1370.

#figure(
  image("../results/figures/roc_curve.png", width: 100%),
  caption: [ROC curve on the dev set. The selected threshold is marked.],
) <fig:roc>

== Test Set Results

With the threshold fixed from the dev set, the model achieves AUC = 0.9317,
recall = 0.8625, precision = 0.4346, and F1 = 0.5780 on the held-out test/4
split.

The low precision is a consequence of class imbalance: the test set contains
roughly 8 normal samples per anomaly, so a 13.7% FPR generates more false
positives than true positives. AUC, which is threshold-independent, is the
more meaningful metric here; the recall of 0.8625 confirms that the model
correctly flags most anomalies.

#figure(
  image("../results/figures/final_score_distribution.png", width: 100%),
  caption: [
  Reconstruction error distribution on the test set.
  Normal samples (rest) concentrate near zero; digit~4
  (anomaly) shifts right, with the selected threshold shown.
  ],
) <fig:dist>

#colbreak()

== Qualitative Analysis

The t-SNE projection of the latent space (@fig:tsne) shows digit~4 (red)
overlapping with one of the rest-class clusters rather than occupying a
clearly separate region. Since the rest digits share a single color in
the visualization, the identity of that cluster is not directly readable
from the plot; @fig:fn resolves this: the digit~4 samples the model
failed to flag closely resemble digit~9, sharing its open diagonal stroke.
Digit~8 (orange), by contrast, appears scattered between two distinct
rest-class clusters rather than grouping with any single class -- consistent
with its higher reconstruction error despite not being the target anomaly.

#figure(
  image("../results/figures/exp4_tsne.png", width: 100%),
  caption: [
    t-SNE of the latent space. Digit 4 forms a distinct cluster;
    false negatives overlap with digit 9.
  ],
) <fig:tsne>

#figure(
  image("../results/figures/qualitative_false_negatives.png", width: 100%),
  caption: [
    False negatives: digit 4 samples that the model classified as normal.
    Most share the diagonal stroke of digit 9, consistent with the
    latent space overlap visible in @fig:tsne.
  ],
) <fig:fn>

= Discussion

*Modular design.* The autoencoder is implemented as three separate
classes -- Encoder, Decoder, and AutoEncoder -- rather than a flat
sequential pipeline. This made it possible to access the encoder
independently for the t-SNE visualization without passing through
the decoder, and to implement the hyperparameter sweeps as a loop
over configurations without rewriting any model code. The training
function follows the same principle: all parameters are explicit
arguments with no hardcoded values.

*A premature conclusion from the baseline.* The course-specific MNIST
file provides data already normalized to $[0, 1]$. Early in development,
before verifying this, a baseline model with $d = 16$ appeared to
reconstruct digits acceptably, which led to a preliminary conclusion
that $d = 16$ was sufficient. After identifying the data format and
rerunning under the correct assumptions, the full sweep showed that
$d = 8$ performs best.

*Dev AUC vs. test AUC.* The model achieves AUC = 0.9638 on the dev set
but AUC = 0.9317 on test/4. The gap reflects the different detection
difficulty of the two anomaly classes. Digit~8, used as the dev proxy,
has a double-loop structure with no analogue in the training distribution,
making it structurally more foreign than digit~4. Digit~4, by contrast,
shares strokes with digits 7 and 9 -- both present in training -- so the
model can approximate its structure and produce a lower reconstruction
error. This is consistent with the per-class error analysis: digit~8
yields higher reconstruction error than digit~4, and even digit~9 (a
normal class) reconstructs more smoothly than digit~8. The dev set is
therefore a slightly optimistic proxy for the final task.

*Discarded experiments.* We initially ran a sweep over activation
functions (ReLU vs. LeakyReLU). The AUC difference was 0.0045 on the
dev set, well within noise for this setup. We replaced that experiment
with the PCA baseline, which answers a more fundamental question: does
non-linearity actually help? The 0.147 AUC gap confirms it does.

*Threshold calibration.* The threshold selection criterion was informed
by our reading of @ruff2021, which surveys evaluation practices for
anomaly detection; we adopted Youden's J statistic ($"TPR" - "FPR"$) as
the operating point criterion on the dev set ROC curve. Because digit~8
produces higher reconstruction error than digit~4, this operating point
is calibrated to a score distribution that does not fully match the one
seen at test time. A more robust protocol would require a small labeled
set of the true anomaly class for threshold calibration, at the cost of
the strict one-touch guarantee maintained throughout this project.

= Conclusion

A fully-connected autoencoder trained on MNIST digits 0--3, 5--7, and~9
detects digit~4 as an anomaly with AUC = 0.9317 and recall = 0.8625 on
a held-out test set. The best configuration uses latent dimension $d = 8$
and encoder widths $(512, 128)$. A PCA baseline under the same protocol
achieves AUC = 0.8165, confirming that non-linear compression adds
meaningful signal for this task. The main limitation is the mismatch
between the dev anomaly (digit~8) and the true anomaly (digit~4): because
digit~8 is structurally more distinctive, dev AUC overestimates test
performance and the threshold is not optimally calibrated for the final
evaluation.

#bibliography("../docs/references.bib", style: "ieee")

] // end columns
