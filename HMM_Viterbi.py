
from Bio import SeqIO
import math
import time
import tracemalloc
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# Default input files (used when the user just presses Enter)
DEFAULT_FASTA = "E_coli_genome.fna"
DEFAULT_GFF = "E_coli_Annotated_Genes.gff"


STATES = ["N", "F1", "F2", "F3", "R3", "R2", "R1"]
IDX = {s: k for k, s in enumerate(STATES)}
K = len(STATES)

NUCLEOTIDES = ["A", "C", "G", "T"]
NUC_IDX = {n: k for k, n in enumerate(NUCLEOTIDES)}

# Structurally allowed transitions (from -> to).
# Anything else gets probability 0, which is what enforces the 3-base periodicity.
ALLOWED = {
    "N":  ["N", "F1", "R3"],
    "F1": ["F2"],
    "F2": ["F3"],
    "F3": ["F1", "N"],
    "R3": ["R2"],
    "R2": ["R1"],
    "R1": ["R3", "N"],
}
USE_STRUCTURAL_MASK = True

# Collapsed views of the 7 states
BINARY_CLASS = np.array(["N", "C", "C", "C", "C", "C", "C"])   # for metrics
STRAND_CLASS = np.array(["N", "F", "F", "F", "R", "R", "R"])   # for plotting


def prompt_for_file(description, default):
    # Keep asking until the user gives an existing file (or accepts the default)
    while True:
        answer = input(f"Enter the {description} file name, default is {default}: ").strip()

        # Strip surrounding quotes in case the path was pasted in quotes
        answer = answer.strip('"').strip("'")

        filename = answer if answer else default

        if os.path.isfile(filename):
            return filename

        print(f"  File not found: {filename}. Please try again.")


fasta_file = prompt_for_file("FASTA genome (should end in .fna)", DEFAULT_FASTA)
gff_file = prompt_for_file("GFF annotation (should end in .gff)", DEFAULT_GFF)

# Start measuring memory
tracemalloc.start()

# Start measuring runtime
start_time = time.perf_counter()

record = SeqIO.read(fasta_file, "fasta")

sequence = str(record.seq).upper()

# Initially label every nucleotide as non-coding (state index 0 = "N")
labels = np.zeros(len(sequence), dtype=np.int8)

with open(gff_file, "r") as file:
    for line in file:

        if line.startswith("#"):
            continue

        columns = line.strip().split("\t")

        if len(columns) < 8:
            continue

        # Only use protein-coding sequences
        if columns[2] != "CDS":
            continue

        # Make sure annotation belongs to this sequence
        if columns[0] != record.id:
            continue

        # Convert GFF coordinates to Python indexes
        start = int(columns[3]) - 1
        end = int(columns[4])
        strand = columns[6]
        phase = int(columns[7]) if columns[7] in ("0", "1", "2") else 0

        # Label the coding region with strand and codon position.
        # Phase = bases to skip from the gene's 5' end to reach the first full codon.
        # Overlapping CDSs: the later annotation overwrites the earlier one.
        if strand == "+":
            for i in range(start, end):
                pos = (i - start - phase) % 3          # counts from the left end
                labels[i] = IDX[f"F{pos + 1}"]
        elif strand == "-":
            for i in range(start, end):
                pos = (end - 1 - i - phase) % 3        # counts from the right end
                labels[i] = IDX[f"R{pos + 1}"]

# Train / test split (first half trains, second half tests)
split_point = len(sequence) // 2

train_sequence = sequence[:split_point]
train_labels = labels[:split_point]

test_sequence = sequence[split_point:]
test_labels = labels[split_point:]

# print(f"Genome length: {len(sequence):,} bp")
# print(f"Training region: 0 - {split_point:,} ({len(train_sequence):,} bp)")
# print(f"Testing region:  {split_point:,} - {len(sequence):,} ({len(test_sequence):,} bp)\n")


def to_int_seq(seq):
    # A,C,G,T -> 0..3 ; anything else (N, R, Y, ...) -> -1
    return np.array([NUC_IDX.get(c, -1) for c in seq], dtype=np.int8)


def calculate_initial_probabilities(lab_int):
    counts = np.bincount(lab_int, minlength=K)
    probabilities = counts / counts.sum()
    return counts, probabilities


def calculate_transition_probabilities(lab_int):
    # Count transitions between consecutive labels
    counts = np.bincount(
        lab_int[:-1].astype(np.int64) * K + lab_int[1:],
        minlength=K * K
    ).reshape(K, K)

    used = counts.astype(float)

    if USE_STRUCTURAL_MASK:
        # Drop counts for structurally impossible transitions (e.g. from
        # overlapping genes) so the codon cycle is strictly enforced.
        mask = np.zeros((K, K))
        for src, dsts in ALLOWED.items():
            for dst in dsts:
                mask[IDX[src], IDX[dst]] = 1
        used = used * mask

    row_sums = used.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1          # avoid divide-by-zero for unseen states
    matrix = used / row_sums
    return counts, matrix


def calculate_emission_probabilities(seq_int, lab_int):
    ok = seq_int >= 0                    # ignore non-ACGT bases when counting
    counts = np.bincount(
        lab_int[ok].astype(np.int64) * 4 + seq_int[ok],
        minlength=K * 4
    ).reshape(K, 4)
    matrix = counts / counts.sum(axis=1, keepdims=True)
    return counts, matrix


train_seq_int = to_int_seq(train_sequence)

# Train the model using ONLY the first half of the genome
initial_counts, initial_probabilities = calculate_initial_probabilities(train_labels)
transition_counts, transition_matrix = calculate_transition_probabilities(train_labels)
emission_counts, emission_matrix = calculate_emission_probabilities(train_seq_int, train_labels)


def viterbi(seq_int, transition_matrix, emission_matrix, initial_probabilities):
    length = len(seq_int)

    # log(0) = -inf is intended here (it forbids impossible paths)
    with np.errstate(divide="ignore"):
        log_init = np.log(initial_probabilities)
        log_T = np.log(transition_matrix)
        log_E = np.log(emission_matrix)

    # Extra last column handles non-ACGT bases (index -1): emission prob 1, log = 0
    log_E = np.hstack([log_E, np.zeros((K, 1))])

    # Backpointers: backpointer[i, s] = best previous state for state s at position i
    backpointer = np.zeros((length, K), dtype=np.uint8)

    v = log_init + log_E[:, seq_int[0]]

    for i in range(1, length):
        scores = v[:, None] + log_T            # scores[from_state, to_state]
        backpointer[i] = scores.argmax(axis=0)
        v = scores.max(axis=0) + log_E[:, seq_int[i]]

    # Backtrack to recover the most likely state sequence
    path = np.empty(length, dtype=np.uint8)
    path[-1] = v.argmax()

    for i in range(length - 1, 0, -1):
        path[i - 1] = backpointer[i, path[i]]

    return path


def calculate_metrics(actual_states, predicted_states):
    # Initialize counts
    true_positive = 0
    false_positive = 0
    false_negative = 0
    true_negative = 0

    # Compare actual labels with predicted labels
    for actual, predicted in zip(actual_states, predicted_states):
        if actual == "C" and predicted == "C":
            true_positive += 1
        elif actual == "N" and predicted == "C":
            false_positive += 1
        elif actual == "C" and predicted == "N":
            false_negative += 1
        elif actual == "N" and predicted == "N":
            true_negative += 1

    # Calculate precision
    precision_C= (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive > 0 else 0
    )

    precision_N= (
            true_negative / (true_negative + false_negative)
            if true_negative + false_negative > 0 else 0
        )

    # Calculate recall
    recall_C = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative > 0 else 0
    )

    recall_N = (
            true_negative / (true_negative + false_positive)
            if true_negative + false_positive > 0 else 0
        )

    # Calculate accuracy
    accuracy = (
        (true_positive + true_negative) /
        len(actual_states)
    )

    # Calculate F1-score
    f1_score_C = (
        2 * precision_C * recall_C / (precision_C + recall_C)
        if precision_C + recall_C > 0 else 0
    )

    f1_score_N = (
        2 * precision_N * recall_N / (precision_N + recall_N)
        if precision_N + recall_N > 0 else 0
    )

    return {
        "Precision (Coding)": precision_C,
        "Recall (Coding)": recall_C,
        "F1-score (Coding)": f1_score_C,
        "True Positives": true_positive,
        "False Positives": false_positive,
        "True Negatives": true_negative,
        "False Negatives": false_negative,
        "Precision (Noncoding)": precision_N,
        "Recall (Noncoding)": recall_N,
        "F1-score (Noncoding)": f1_score_N,
        "Accuracy": accuracy,
    }


# Display initial probabilities (learned from the training half)
print("Parameters learned from Training half: ")
print("Initial Counts:", dict(zip(STATES, initial_counts.tolist())))
print("Initial Probabilities:",
      {s: round(float(p), 4) for s, p in zip(STATES, initial_probabilities)})

# Display transition results
print("\nTransition Counts (rows = from, columns = to):")
print("      " + "".join(f"{s:>10}" for s in STATES))
for s, row in zip(STATES, transition_counts):
    print(f"{s:>4}  " + "".join(f"{int(c):>10}" for c in row))

print("\nTransition Probability Matrix"
      + (" (structurally masked):" if USE_STRUCTURAL_MASK else ":"))
print("      " + "".join(f"{s:>10}" for s in STATES))
for s, row in zip(STATES, transition_matrix):
    print(f"{s:>4}  " + "".join(f"{p:>10.5f}" for p in row))

# Display emission results
print("\nEmission Counts:")
print("      " + "".join(f"{n:>10}" for n in NUCLEOTIDES))
for s, row in zip(STATES, emission_counts):
    print(f"{s:>4}  " + "".join(f"{int(c):>10}" for c in row))

print("\nEmission Probability Matrix:")
print("      " + "".join(f"{n:>10}" for n in NUCLEOTIDES))
for s, row in zip(STATES, emission_matrix):
    print(f"{s:>4}  " + "".join(f"{p:>10.4f}" for p in row))

# Run Viterbi on the TESTING half only
test_seq_int = to_int_seq(test_sequence)

path = viterbi(
    test_seq_int,
    transition_matrix,
    emission_matrix,
    initial_probabilities
)

# Collapse the 7 states to Coding / Non-coding for evaluation
predicted_labels = BINARY_CLASS[path].tolist()
test_labels_binary = BINARY_CLASS[test_labels].tolist()

# Evaluate predictions against the annotations of the testing half
metrics = calculate_metrics(test_labels_binary, predicted_labels)

print("\nPerformance Metrics (testing half, coding vs non-coding):")
for metric, value in metrics.items():
    if isinstance(value, float):
        print(f"{metric}: {value:.4f}")
    else:
        print(f"{metric}: {value:,}")

# Extra: how well did the model recover strand + codon position?
state_accuracy = float((path == test_labels).mean())
print(f"\n7-state accuracy (strand + codon position): {state_accuracy:.4f}")

# Stop measuring runtime
end_time = time.perf_counter()

# Get memory usage
current_memory, peak_memory = tracemalloc.get_traced_memory()

# Stop memory tracking
tracemalloc.stop()

# Display results
runtime = end_time - start_time

print(f"\nRuntime: {runtime:.4f} seconds")
print(f"Current memory: {current_memory / (1024 ** 2):.2f} MB")
print(f"Peak memory: {peak_memory / (1024 ** 2):.2f} MB")

# Plot the predicted vs actual coding regions
# Regions are drawn by strand: green = forward gene, blue = reverse gene, gray = non-coding. "offset" 
# shifts positions so the testing half is drawn at its true genome coordinates.
# Made 2 Plots. The first one has blue (everse gene) and the second one combind the forward and reverse 
# gene to green (coding) and gray (non-coding).
PLOT_COLORS = {"F": "green", "R": "royalblue", "C": "green", "N": "gray"}

def get_regions(states, offset=0):
    regions = []
    start = 0
    current = states[0]

    for i, state in enumerate(states[1:], 1):
        if state != current:
            regions.append((start + offset, i - start, current))
            start = i
            current = state

    regions.append((start + offset, len(states) - start, current))
    return regions

def plot_track(ax, regions, y, segment_start, segment_end):
    for start, length, state in regions:
        region_end = start + length

        clipped_start = max(start, segment_start)
        clipped_end = min(region_end, segment_end)

        if clipped_start < clipped_end:
            ax.broken_barh(
                [(clipped_start, clipped_end - clipped_start)],
                (y, 8),
                facecolors=PLOT_COLORS[state]
            )


actual_strand_labels = STRAND_CLASS[test_labels].tolist()
predicted_strand_labels = STRAND_CLASS[path].tolist()

# Region lists for the top (strand) panel
actual_regions = get_regions(actual_strand_labels, offset=split_point)
predicted_regions = get_regions(predicted_strand_labels, offset=split_point)

# Region lists for the bottom (coding vs non-coding) panel
actual_regions_binary = get_regions(test_labels_binary, offset=split_point)
predicted_regions_binary = get_regions(predicted_labels, offset=split_point)

# Divide the testing half into 10 equal segments (in genome coordinates)
numBoundary = 10
test_length = len(test_sequence)
segment_boundaries = [
    split_point + i * test_length // numBoundary
    for i in range(numBoundary + 1)
]

# Get the boundaries of the whole testing region
segment_start = segment_boundaries[0]
segment_end = segment_boundaries[numBoundary]

fig, (ax, ax_binary) = plt.subplots(
    2, 1, figsize=(14, 7), sharex=True
)

def draw_panel(panel, actual, predicted):
    plot_track(panel, actual, 15, segment_start, segment_end)
    plot_track(panel, predicted, 3, segment_start, segment_end)
    panel.set_yticks([19, 7])
    panel.set_yticklabels(["Annotated", "Predicted"])
    panel.set_ylim(0, 27)
    panel.grid(axis="x", alpha=0.3)

# Top panel: strand-aware
draw_panel(ax, actual_regions, predicted_regions)
ax.legend(
    handles=[
        Patch(facecolor="green", label="Coding, forward (+)"),
        Patch(facecolor="royalblue", label="Coding, reverse (-)"),
        Patch(facecolor="gray", label="Non-coding (N)")
    ],
    loc="upper right",
    title="Genomic Region (by strand)"
)

# Bottom panel: coding vs non-coding only
draw_panel(ax_binary, actual_regions_binary, predicted_regions_binary)
ax_binary.legend(
    handles=[
        Patch(facecolor="green", label="Coding (C)"),
        Patch(facecolor="gray", label="Non-coding (N)")
    ],
    loc="upper right",
    title="Genomic Region (coding only)"
)

# Set x-axis formatting (shared, so one formatter covers both)
ax_binary.xaxis.set_major_formatter(
    plt.FuncFormatter(
        lambda position, _: f"{position / 1_000_000:.2f}"
    )
)
ax_binary.set_xlabel("Genome Position (Mbp)")

# sharex hides the top panel's tick labels by default; turn them back on
ax.tick_params(axis="x", labelbottom=True)
ax.set_xlabel("Genome Position (Mbp)")


# Update title based on the currently displayed segment
def update_title(ax):
    start, end = ax.get_xlim()

    center = (start + end) / 2

    segment_number = min(
        max(int((center - split_point) / (test_length / numBoundary)) + 1, 1),
        numBoundary
    )

    ax.set_title(
        f"Test Region Segment {segment_number} of {numBoundary} "
        f"({start / 1_000_000:.2f}–"
        f"{end / 1_000_000:.2f} Mbp)"
    )

ax.callbacks.connect(
    "xlim_changed",
    update_title
)

# Set the initial view to segment 1 (the shared axis moves both panels)
ax.set_xlim(
    segment_boundaries[0],
    segment_boundaries[1]
)

update_title(ax)
plt.tight_layout()

# Get Matplotlib's existing navigation toolbar (None on non-interactive backends)
toolbar = getattr(fig.canvas.manager, "toolbar", None)

if toolbar is not None:
    for i in range(numBoundary):
        ax.set_xlim(
            segment_boundaries[i],
            segment_boundaries[i + 1]
        )
        toolbar.push_current()

    # Return to the first segment
    for i in range(numBoundary - 1):
        toolbar.back()

plt.show()