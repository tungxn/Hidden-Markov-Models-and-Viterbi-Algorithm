# Hidden-Markov-Models-and-Viterbi-Algorithm
This Application will take in a genome in FASTA format and an annotated gene file, then it will create a Hidden Markov Models and apply the Viterbi Algorithm to calculate the most probable patern of encoding and nonencoding gene.
Before running the program, download the required packeges.
In terminal, cd into the project directory and run the following command to install the required packages:
python3 -m pip install matplotlib
python3 -m pip install biopython

To run this, go to the directory that this project is in, and type into the terminal:
python3 HMM_Viterbi.py

You will be prompted to input the name of the genome file and the annotated genes file or leave it as blank to use the default files of the E. coli bacteria and press enter.
The Python script should work normally and output the Initial Counts of coding and noncoding, Transition Counts, Transition Probability Matrix, Emission Counts, Emission Probability Matrix, the Performance Metrics, the runtime and memory allocation in the terminal and then open a new window to show the plot the predicted vs actual coding regions.