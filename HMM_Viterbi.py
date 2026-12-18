from Bio import SeqIO
import math
import time
import tracemalloc
import os
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# Default input files (used when the user just presses Enter)
DEFAULT_FASTA = "E_coli_genome.fna"
DEFAULT_GFF = "E_coli_Annotated_Genes.gff"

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

# Initially label every nucleotide as non-coding
labels = ["N"] * len(sequence)


with open(gff_file, "r") as file:
    for line in file:

        if line.startswith("#"):
            continue

        columns = line.strip().split("\t")

        # Only use protein-coding sequences
        if columns[2] != "CDS":
            continue

        # Make sure annotation belongs to this sequence
        if columns[0] != record.id:
            continue

        # Convert GFF coordinates to Python indexes
        start = int(columns[3]) - 1
        end = int(columns[4])

        # Label the coding region
        for i in range(start, end):
            labels[i] = "C"

split_point = len(sequence) // 2

train_sequence = sequence[:split_point]
train_labels = labels[:split_point]

test_sequence = sequence[(split_point + 1):]
test_labels = labels[(split_point + 1):]

print(f"Genome length: {len(sequence):,} bp")
print(f"Training region: 0 - {split_point:,} ({len(train_sequence):,} bp)")
print(f"Testing region:  {split_point:,} - {len(sequence):,} ({len(test_sequence):,} bp)\n")

def calculate_initial_probabilities(inLabels):
    initial_counts = {
        "C": 0,
        "N": 0
    }

    # Count every annotated nucleotide in the training data
    for label in inLabels:
        initial_counts[label] += 1

    total = sum(initial_counts.values())

    # Calculate the probability of each state
    initial_probabilities = {
        state: initial_counts[state] / total
        for state in ["C", "N"]
    }
    return initial_counts, initial_probabilities


def calculate_transition_probabilities(inLabels):
    states = ["C", "N"]

    # Initialize transition counts
    counts = {
        "C": {"C": 0, "N": 0},
        "N": {"C": 0, "N": 0}
    }

    # Count transitions between consecutive input labels
    for i in range(len(inLabels) - 1):
        current_state = inLabels[i]
        next_state = inLabels[i + 1]
        counts[current_state][next_state] += 1

    # Calculate probabilities
    transition_matrix = {}

    for state in states:
        total = sum(counts[state].values())
        transition_matrix[state] = {}

        for next_state in states:
            transition_matrix[state][next_state] = (
                counts[state][next_state]
            ) / total

    return counts, transition_matrix

def calculate_emission_probabilities(sequence, inLabels):
    states = ["C", "N"]
    nucleotides = ["A", "T", "G", "C"]

    # Initialize emission counts
    counts = {
        "C": {"A": 0, "T": 0, "G": 0, "C": 0},
        "N": {"A": 0, "T": 0, "G": 0, "C": 0}
    }

    # Count nucleotides for each hidden state
    for nucleotide, state in zip(sequence.upper(), inLabels):
        if nucleotide in nucleotides:
            counts[state][nucleotide] += 1

    # Calculate probabilities
    emission_matrix = {}

    for state in states:
        total = sum(counts[state].values())
        emission_matrix[state] = {}
        for nucleotide in nucleotides:
            emission_matrix[state][nucleotide] = (
                counts[state][nucleotide]
            ) / total

    return counts, emission_matrix

# Train the model using ONLY the first half of the genome
initial_counts, initial_probabilities = (
    calculate_initial_probabilities(train_labels)
)

transition_counts, transition_matrix = (
    calculate_transition_probabilities(train_labels)
)

emission_counts, emission_matrix = (
    calculate_emission_probabilities(train_sequence, train_labels)
)

def viterbi(sequence, transition_matrix, emission_matrix, initial_probabilities):
    states = ["C", "N"]
    nucleotides = ["A", "T", "G", "C"]
    length = len(sequence)

    def log_probability(probability):
        if probability == 0:
            return float("-inf")
        return math.log(probability)

    # Store previous probabilities
    previous = {}

    # Store backpointers using compact byte arrays
    backpointer_C = bytearray(length)
    backpointer_N = bytearray(length)

    # Initialize first nucleotide
    for state in states:
        emission = emission_matrix[state].get(sequence[0], 0)

        if sequence[0] not in nucleotides:
            emission = 1.0

        previous[state] = (
            log_probability(initial_probabilities[state])
            + log_probability(emission)
        )

    # Process remaining nucleotides
    for i in range(1, length):
        nucleotide = sequence[i]
        current = {}

        for state in states:
            if nucleotide in nucleotides:
                emission = emission_matrix[state][nucleotide]
            else:
                emission = 1.0

            emission_log = log_probability(emission)

            probability_C = (
                previous["C"]
                + log_probability(transition_matrix["C"][state])
                + emission_log
            )

            probability_N = (
                previous["N"]
                + log_probability(transition_matrix["N"][state])
                + emission_log
            )

            if probability_C >= probability_N:
                current[state] = probability_C
                best_previous = 0
            else:
                current[state] = probability_N
                best_previous = 1

            if state == "C":
                backpointer_C[i] = best_previous
            else:
                backpointer_N[i] = best_previous

        previous = current

    # Determine the final state
    if previous["C"] >= previous["N"]:
        final_state = 0
    else:
        final_state = 1

    # Backtrack to recover the most likely sequence
    predicted_labels = [""] * length

    predicted_labels[length - 1] = states[final_state]

    for i in range(length - 1, 0, -1):
        if final_state == 0:
            final_state = backpointer_C[i]
        else:
            final_state = backpointer_N[i]

        predicted_labels[i - 1] = states[final_state]

    return predicted_labels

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
    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive > 0 else 0
    )

    # Calculate recall
    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative > 0 else 0
    )

    # Calculate accuracy
    accuracy = (
        (true_positive + true_negative) /
        len(actual_states)
    )

    # Calculate F1-score
    f1_score = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0
    )

    return {
        "Precision": precision,
        "Recall": recall,
        "Accuracy": accuracy,
        "F1-score": f1_score,
        "True Positives": true_positive,
        "False Positives": false_positive,
        "True Negatives": true_negative,
        "False Negatives": false_negative, 
    }


# Display initial probabilities (learned from the training half)
print("=== Parameters learned from TRAINING half ===")
print("Initial Counts:", initial_counts)
print("Initial Probabilities:", initial_probabilities)

# Display transition results
print("\nTransition Counts:")
for state, transitions in transition_counts.items():
    print(state, transitions)

print("\nTransition Probability Matrix:")
for state, transitions in transition_matrix.items():
    print(state, transitions)

# Display emission results
print("\nEmission Counts:")
for state, emissions in emission_counts.items():
    print(state, emissions)

print("\nEmission Probability Matrix:")
for state, emissions in emission_matrix.items():
    print(state, emissions)

# Run Viterbi on the TESTING half only
predicted_labels = viterbi(
    test_sequence,
    transition_matrix,
    emission_matrix,
    initial_probabilities
)

# Evaluate predictions against the annotations of the testing half
metrics = calculate_metrics(test_labels, predicted_labels)

print("\nPerformance Metrics (testing half):")
for metric, value in metrics.items():
    print(f"{metric}: {value:.4f}")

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

# plot the predicted vs actual coding regions
# "offset" shifts positions so the testing half is drawn at its true
# genome coordinates (e.g. starting at ~2.32 Mbp instead of 0).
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
            color = "green" if state == "C" else "gray"

            ax.broken_barh(
                [(clipped_start, clipped_end - clipped_start)],
                (y, 8),
                facecolors=color
            )

actual_regions = get_regions(test_labels, offset=split_point)
predicted_regions = get_regions(predicted_labels, offset=split_point)

# Divide the TESTING half into 10 equal segments (in genome coordinates)
numBoundary = 10
test_length = len(test_sequence)
segment_boundaries = [
    split_point + i * test_length // numBoundary
    for i in range(numBoundary + 1)
]

# Create ONE plot
fig, ax = plt.subplots(figsize=(14, 4))

# Get the boundaries of the whole testing region
segment_start = segment_boundaries[0]
segment_end = segment_boundaries[numBoundary]

# Plot annotated and predicted regions
plot_track(ax, actual_regions, 15, segment_start, segment_end)
plot_track(ax, predicted_regions, 3, segment_start, segment_end)

# Set y-axis labels
ax.set_yticks([19, 7])
ax.set_yticklabels(["Annotated", "Predicted"])

# Set x-axis formatting
ax.xaxis.set_major_formatter(
    plt.FuncFormatter(
        lambda position, _: f"{position / 1_000_000:.2f}"
    )
)

ax.set_ylim(0, 27)

# Add legend
legend_elements = [
    Patch(facecolor="green", label="Coding (C)"),
    Patch(facecolor="gray", label="Non-coding (N)")
]

ax.legend(
    handles=legend_elements,
    loc="upper right",
    title="Genomic Region"
)

# Set labels
ax.set_xlabel("Genome Position (Mbp)")
ax.grid(axis="x", alpha=0.3)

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

# Set the initial view to segment 1
ax.set_xlim(
    segment_boundaries[0],
    segment_boundaries[1]
)

update_title(ax)
plt.tight_layout()

# Get Matplotlib's existing navigation toolbar
toolbar = fig.canvas.manager.toolbar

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
