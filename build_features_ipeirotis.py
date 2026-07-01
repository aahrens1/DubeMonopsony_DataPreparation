# Builds the DETERMINISTIC feature matrix for ipeirotis and the
# gadiraju_categories deliverable, without the non-deterministic ML features.
#

import os

from global_settings import output_paths
from prepare_ml import (loadCleanedData, parseTimes, computeSimpleFeatures,
                        computeIndicatorFeatures, computeQualificationFeatures,
                        checkNulls, fixNulls)

def buildDeterministicFeatures(dataset="ipeirotis"):
    # computeIndicatorFeatures writes gadiraju_categories_<ds>.csv into ml_input/,
    # so make sure it exists before we start.
    ml_input_path = output_paths["ml_input"]
    if not os.path.isdir(ml_input_path):
        os.makedirs(ml_input_path)

    hit_df = loadCleanedData(dataset)   # loads cleaned_data/<ds>_cleaned.pkl + meandiff_*

    # --- verbatim setup from prepare_ml.generateNumericFeatures (deterministic part) ---
    indicative_map = {"easy": "easy", "transcribe": "transcr",
        "writing": "writ", "audio": "audio", "image": "image|picture", "video": "video",
        "bonus": "bonus", "copy": "copy", "search": "search", "identify": "ident",
        "text": "text", "date": "date", "fun": "fun", "simple": "simpl",
        "summarize": "summar", "only": "only", "improve": "improve", "five": "five|5",
        "questionmark": "\\?", "exclamation": "!"}
    gadiraju_map = {"find": "find", "check": "check", "match": "match", "choose": "choose",
        "categorize": "categor", "suggest": "suggest", "translate": "translat",
        "survey": "survey", "click": "click", "link": "link", "read": "read"}
    gadiraju_categories = {'IF': ['find'], 'VV': ["check", "match"], 'IA': ['choose', 'categorize'],
                           'CC': ['suggest', 'translate'], 'S': ['survey'], 'CA': ['click', 'link', 'read']}
    indicative_map.update(gadiraju_map)
    list_sep = "\\|" if dataset == "textlab_10" else "',"

    parseTimes(hit_df, dataset)
    feature_df = hit_df[["duration", "log_duration", "reward", "log_reward",
                         "meandiff_lreward", "meandiff_ldur", "time_allotted"]].copy()
    computeSimpleFeatures(hit_df, feature_df, dataset, list_sep)
    # EMPTY top dicts -> only the deterministic keyword indicators; no RF n-gram columns.
    # (Also writes ../ml_input/gadiraju_categories_<dataset>.csv as a side effect.)
    computeIndicatorFeatures(hit_df, feature_df, dataset, indicative_map, gadiraju_categories, {}, {}, {})
    if dataset == "ipeirotis":
        computeQualificationFeatures(hit_df, feature_df, list_sep)
    checkNulls(feature_df)
    fixNulls(feature_df)

    out = os.path.join(ml_input_path, "feature_" + dataset + "_fullab.csv")
    # match the reference structure: unnamed RangeIndex + group_id as a column
    feature_df.reset_index().to_csv(out, index=True)
    print("Wrote " + out + "  (" + str(feature_df.shape[0]) + " rows, "
          + str(feature_df.shape[1] + 2) + " cols incl. index+group_id)")

if __name__ == "__main__":
    import sys
    buildDeterministicFeatures(sys.argv[1] if len(sys.argv) > 1 else "ipeirotis")
