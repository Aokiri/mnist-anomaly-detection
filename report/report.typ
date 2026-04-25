// Anomaly Detection with Autoencoders on MNIST
// Unsupervised Learning - Midterm Project, SUPSI 2026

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
    Unsupervised Learning - Midterm Project \
    Scuola universitaria professionale della Svizzera italiana, Spring 2026
  ]
  #v(10pt)
]

// ========== ABSTRACT (full width) ==========

#align(center)[#text(weight: "bold")[Abstract]]
#v(4pt)

#block(inset: (x: 1.5cm))[
  #text(size: 9.5pt)[
    Lorem ipsum abstract placeholder. Describe the problem (anomaly detection on
    MNIST), the approach (autoencoder trained on normal digits, reconstruction
    error as anomaly score), key experimental findings (best latent dim, AUC on
    dev set), and final result on held-out test set in 4--6 sentences.
  ]
]

#v(12pt)
#line(length: 100%, stroke: 0.5pt)
#v(8pt)

// ========== TWO-COLUMN BODY ==========

#columns(2, gutter: 14pt)[

= Introduction

Placeholder. Motivate anomaly detection, the autoencoder-based approach, and
the specific task (digit 4 as anomaly class). State the structure of the paper.

= Data and Experimental Setup

== Dataset and Splits

Describe MNIST, the three-class partition (rest / 8 / 4), and the role of each
split: training on rest only, hyperparameter selection on the dev set
(test/rest + test/8), final evaluation on test/4.

#figure(
  rect(width: 100%, height: 3.5cm, fill: luma(230)),
  caption: [Class distribution across splits.],
)

== Evaluation Protocol

Explain that the anomaly score is the per-sample reconstruction error, that
the threshold is selected on the dev set via the ROC curve (Youden's J), and
that test/4 is touched exactly once.

= Model Architecture

Describe the fully-connected autoencoder: encoder maps $bold(x) in RR^784$
to a latent vector $bold(z) in RR^d$, decoder reconstructs
$hat(bold(x)) in RR^784$. The anomaly score for sample $bold(x)$ is:

$ s(bold(x)) = 1/784 sum_(i=1)^784 (x_i - hat(x)_i)^2 $

Mention activation functions, output activation (Sigmoid), and loss (MSE).

= Experiments

== Latent Dimension Sweep

Describe the values of $d$ tested (e.g. 4, 8, 16, 32, 64) and the criterion
used for selection (AUC on dev set).

#figure(
  rect(width: 100%, height: 3.5cm, fill: luma(230)),
  caption: [AUC vs. latent dimension on the dev set.],
)

== Architecture Depth Sweep

Describe the hidden layer configurations tested and the results.

= Results

== Dev Set

ROC curve and AUC for the best configuration. Selected threshold and the
corresponding precision/recall.

#figure(
  rect(width: 100%, height: 4cm, fill: luma(230)),
  caption: [ROC curve on the dev set. The selected threshold is marked.],
)

== Final Evaluation on Test/4

Report AUC, precision, recall, and F1 with the threshold fixed from the dev
set. One sentence on whether results held.

#figure(
  rect(width: 100%, height: 3.5cm, fill: luma(230)),
  caption: [Reconstruction error distribution — normal (rest) vs anomaly (4).],
)

== Qualitative Analysis

#figure(
  rect(width: 100%, height: 3cm, fill: luma(230)),
  caption: [
    Top row: original digits. Bottom row: reconstructions.
    Left columns: low-error (rest). Right columns: high-error (digit 4).
  ],
)

= Conclusion

Summarize findings, best configuration, final AUC. One sentence on limitations
(e.g. threshold sensitivity, unseen variation within rest class).

// ========== REFERENCES ==========

// #bibliography("references.bib")

] // end columns