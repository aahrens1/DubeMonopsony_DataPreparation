# Runs the full Python half of the pipeline for one dataset in a single step, chaining
# what used to be two manual steps (group stats + clean, then features):
#   1. computeGroupStats          -> $OUT/group_data/<ds>_group.pkl
#   2. cleanGroupData             -> $OUT/cleaned_data/<ds>_cleaned.pkl
#   3. export the cleaned .pkl    -> $OUT/cleaned_data/<ds>_cleaned.csv   (the R step reads the CSV)
#   4. buildDeterministicFeatures -> $OUT/ml_input/feature_<ds>_fullab.csv
#                                    $OUT/ml_input/gadiraju_categories_<ds>.csv


import argparse
import os

import pandas as pd

from global_settings import output_paths
from compute_group_stats import computeGroupStats
from clean_group_data import cleanGroupData
from build_features_ipeirotis import buildDeterministicFeatures


def buildDataset(dataset="ipeirotis"):
    # 1. group-level stats + metadata merge -> group_data/<ds>_group.pkl
    computeGroupStats(dataset)

    # 2. winsorize / clean -> cleaned_data/<ds>_cleaned.pkl
    cleanGroupData(dataset)

    # 3. clean_group_data writes only the .pkl; the R step reads the .csv, so export it
    #    here from the same OUT_DIR/cleaned_data path (matches the old inline command).
    cleaned_dir = output_paths["cleaned"]
    pkl = os.path.join(cleaned_dir, dataset + "_cleaned.pkl")
    csv = os.path.join(cleaned_dir, dataset + "_cleaned.csv")
    pd.read_pickle(pkl).reset_index().to_csv(csv, index=False)
    print("Wrote " + csv)

    # 4. deterministic feature matrix + gadiraju categories -> ml_input/
    buildDeterministicFeatures(dataset)


def main():
    argparse.ArgumentParser(
        description="Run the full ipeirotis Python pipeline (group stats -> clean -> features).").parse_args()
    buildDataset("ipeirotis")


if __name__ == "__main__":
    main()
