"""First task: find out what you are actually working with.

Run this before writing a single line of model code. The numbers it prints
decide several design choices and at least two claims in your report.

    python scripts/explore_data.py

What you must be able to answer when it finishes
------------------------------------------------
  Q1. How many molecules are in train / valid / test for each of the four
      tasks? How does this compare to the counts in your proposal?
  Q2. For the three classification tasks: what is the positive class rate in
      train vs test? If they differ a lot, AUROC is still fine but accuracy
      and calibration are not comparable across splits.
  Q3. For LD50: what is the label distribution? Is it skewed? Would you model
      it on the raw scale or log scale, and does TDC already log it?
  Q4. How many SMILES fail to parse? How many are duplicates after
      canonicalisation? How many are mixtures?
  Q5. Is the test split identical across seeds? (Run the verifier.)
  Q6. Given the test set sizes you just printed, how large does a difference
      in AUROC have to be before you would believe it? Guess now, then we
      will compute it properly with a bootstrap.

Q6 is the one that matters most. Write your guess down before you compute it.
"""

from __future__ import annotations

# TODO(you): implement. Suggested shape:
#
#   1. Instantiate the benchmark group once (it downloads ~tens of MB).
#   2. Print group.dataset_names so you can fill in TASKS with exact strings.
#   3. For each task in TASKS:
#        - load_task(task, seed=1)
#        - print split sizes, label stats
#        - run standardize_frame on each split, print the CleaningReport
#   4. For one task, call verify_test_split_is_fixed and print the result.
#   5. Save a summary table to results/data_summary.csv so you can put it on
#      the poster without re-running anything.
#
# Keep the output copy-pasteable. You will be showing it to your coach on 18/11.


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
