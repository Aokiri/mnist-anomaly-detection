// Anomaly Detection with Autoencoders on MNIST

#set page(
  paper: "a4",
  margin: (x: 1.8cm, y: 2cm),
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
    detect digit 4. Hyperparameters are selected on a dev set that includes
    digit 8 as a soft anomaly proxy; digit 4 is touched exactly once during
    final evaluation. The best configuration (latent dimension $d = 8$,
    encoder widths $(512, 128)$) achieves AUC = 0.9638 on the dev set and
    AUC = 0.9317 on the held-out test set, with recall = 0.8625 and
    F1 = 0.5780. A PCA baseline under the same protocol achieves AUC = 0.8165,
    confirming that non-linear compression adds meaningful signal for this task.
  ]
]

#v(12pt)
#line(length: 100%, stroke: 0.5pt)
#v(8pt)

// ========== TWO-COLUMN BODY ==========

#columns(2, gutter: 14pt)[

= Introduction

Anomaly detection is the problem of identifying samples that deviate from a
learned notion of normality, without labeled anomalies at training time.
Autoencoders are a natural fit for this setting: trained exclusively on normal
data, they learn a compact representation of the normal distribution.
Samples outside that distribution reconstruct poorly, producing a higher
reconstruction error that serves as the anomaly score @ruff2021.

We apply this approach to MNIST, treating digit 4 as the anomaly class and
training only on the remaining digits. A separate held-out digit (8) acts as
an anomaly proxy for hyperparameter selection, keeping the true anomaly class
unseen until final evaluation. We compare the autoencoder against a PCA
baseline to assess the contribution of non-linear compression, and examine
the latent space qualitatively via t-SNE.

= Data and Experimental Setup

== Dataset and Splits

The dataset is a course-specific variant of MNIST with pixel values
normalized to $[0, 1]$ (float32) and one-hot encoded labels. We partition
samples by digit into three groups:

- *Training set (rest):* digits 0--3, 5--7, 9. Used exclusively for training.
- *Dev set:* test split of rest + test split of digit 8. Used for
  hyperparameter selection; digit 8 acts as a soft anomaly proxy.
- *Test set (4):* test split of digit 4. Touched exactly once, during
  final evaluation.

#colbreak()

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
on the rest partition only.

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
    [*AUC*],   [--],   [--],   [*0.9477*], [--],   [--],
    table.hline(),
  ),
  caption: [Dev set AUC across latent dimensions. Best in bold.],
) <tab:nz>

The best value is $d = 8$: lower dimensions compress too aggressively and
lose structure; higher dimensions allow the model to memorize normal variation,
reducing the reconstruction gap for anomalies.

// Replace rect with: image("../results/figures/auc_vs_nz.png", width: 100%)
#figure(
  rect(width: 100%, height: 3.5cm, fill: luma(230)),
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

The autoencoder outperforms PCA by 0.147 AUC points, confirming that
non-linear representations capture structure that linear methods miss.

= Final Evaluation

== Threshold Selection

The decision threshold is selected on the dev set by maximizing Youden's J
on the ROC curve (@fig:roc). The selected threshold (0.024015) yields
TPR = 0.9723 and FPR = 0.1370.

// Replace rect with: image("../results/figures/roc_curve.png", width: 100%)
#figure(
  rect(width: 100%, height: 3.8cm, fill: luma(230)),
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

// Replace rect with: image("../results/figures/score_distribution.png", width: 100%)
#figure(
  rect(width: 100%, height: 3.2cm, fill: luma(230)),
  caption: [
    Reconstruction error distribution on the dev set.
    Normal samples (rest) concentrate near zero; digit 8 and
    digit 4 shift right.
  ],
) <fig:dist>

== Qualitative Analysis

The t-SNE projection of the latent space (@fig:tsne) shows that digit 4
forms a cluster clearly separated from the rest digits, with false negatives
concentrated near digit 9 -- consistent with the visual similarity between
these two classes (shared diagonal stroke). @fig:recon confirms this: the
model reconstructs digit 4 with visible artifacts, while normal digits are
reproduced faithfully.

// Replace rect with: image("../results/figures/tsne.png", width: 100%)
#figure(
  rect(width: 100%, height: 3.2cm, fill: luma(230)),
  caption: [
    t-SNE of the latent space. Digit 4 forms a distinct cluster;
    false negatives overlap with digit 9.
  ],
) <fig:tsne>

// Replace rect with: image("../results/figures/reconstructions.png", width: 100%)
#figure(
  rect(width: 100%, height: 3.2cm, fill: luma(230)),
  caption: [
    Reconstruction examples. Low-error normal digits (left) vs.
    high-error anomalies -- digit 4 (right).
  ],
) <fig:recon>

= Discussion

*Dev AUC vs. test AUC.* The model achieves 0.9638 on the dev set but 0.9317
on test/4. The gap is explained by the different detection difficulty of the
two anomaly classes. Digit 8, used as the dev anomaly proxy, has a double-loop
structure with no analogue in the training distribution, making it
structurally more foreign than digit 4. Digit 4 overlaps with digits 7 and
9 in the training set, which provides a smoother path to low reconstruction
error and a harder separation problem. The dev set is therefore a slightly
optimistic proxy for the final task.

*Discarded experiments.* We initially ran a sweep over activation functions
(ReLU vs. LeakyReLU). The AUC difference was 0.0045 on the dev set, which
is well within noise for this setup. We replaced that experiment with the PCA
baseline, which answers a more fundamental question: does non-linearity
actually help? The 0.147 AUC gap confirms it does.

*Threshold calibration.* The decision threshold is calibrated on the dev set
anomaly (digit 8), not on digit 4. Because digit 8 produces higher
reconstruction error, the operating point obtained via Youden's J optimizes
for a slightly different score distribution than the one seen at test time.
A more robust protocol would hold out a small labeled set of the true anomaly
class for threshold calibration, at the cost of the strict one-touch guarantee.

= Conclusion

A fully-connected autoencoder trained on MNIST digits 0--3, 5--7, and 9
detects digit 4 as an anomaly with AUC = 0.9317 and recall = 0.8625 on a
held-out test set. The best configuration uses latent dimension $d = 8$ and
encoder widths $(512, 128)$. A PCA baseline under the same protocol achieves
AUC = 0.8165, confirming that non-linear compression is meaningful for this
task. The main limitation is that the dev anomaly (digit 8) is structurally
more distinctive than the test anomaly (digit 4), so dev AUC overestimates
test performance; threshold calibration on the true anomaly class would
give a better-calibrated operating point.

#bibliography("../docs/references.bib", style: "ieee")

] // end columns
