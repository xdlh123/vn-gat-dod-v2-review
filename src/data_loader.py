# -*- coding: utf-8 -*-
"""Minimal feature readers for the VN-GAT-DOD v2 pipeline.

Only the two readers that the released scripts consume are kept here:
``load_cell_features`` and ``load_drug_features``. Column handling, file naming
and the z-scoring rule are identical to the upstream baseline loader; the model
and dataset utilities of that file are not needed by this release.

The returned per-view DataFrames are indexed by cell line / drug identifier; the
list order follows ``FEATURE_CELL_FILES`` / ``FEATURE_DRUG_FILES`` (the callers
map views by name, so the order only fixes which view is the first element).
"""
import os

import numpy as np
import pandas as pd

# View name -> CSV file name. Insertion order is significant (see module docstring).
FEATURE_DRUG_FILES = {
    "1d": "1d.csv",
    "2dMACCS": "2dMACCS.csv",
    "2dmorgan": "2dmorgan.csv",
    "3d": "3d.csv",
    "physicochemical": "physicochemical.csv",
    "druggene": "druggene.csv",
}
FEATURE_CELL_FILES = {
    "atent_joint": "atent_joint.csv",
    "copynumber": "copynumber.csv",
    "crisprcas9": "crisprcas9.csv",
    "metabolomics": "metabolomics.csv",
    "methylation": "methylation.csv",
    "proteomics": "proteomics.csv",
    "driver_transcriptomics": "driver_transcriptomics.csv",
    "transcriptomics": "transcriptomics.csv",
    "driver_gsva_scores": "driver_gsva_scores.csv",
    "gsva_scores": "gsva_scores.csv",
    "driver_mutations": "driver_mutations.csv",
    "mutations": "mutations.csv",
    "mirna": "mirna.csv",
    "driver_copynumber": "driver_copynumber.csv",
    "driver_crisprcas9": "driver_crisprcas9.csv",
    "driver_methylation": "driver_methylation.csv",
    "driver_proteomics": "driver_proteomics.csv",
    "cpv_transcriptomics": "cpv_transcriptomics.csv",
    "cpv_crisprcas9": "cpv_crisprcas9.csv",
    "cpv_methylation": "cpv_methylation.csv",
    "cpv_proteomics": "cpv_proteomics.csv",
}

# Views that must NOT be z-scored here (binary mutation / copy-number matrices).
_NO_ZSCORE_CELL = ("mutation", "driver_mutations", "copynumber")
# Drug views that are z-scored here (the 2D fingerprints are left on their raw scale).
_ZSCORE_DRUG = ("1d", "physicochemical")


def load_cell_features(base_path, cell_feature_subset=None, mode="split"):
    """Load cell-line views.

    Returns ``(list_of_DataFrame, list_of_view_names)`` when ``mode='split'``,
    otherwise the horizontally concatenated DataFrame.
    """
    frames, names = [], []
    for feature_type, file_name in FEATURE_CELL_FILES.items():
        if cell_feature_subset is not None and feature_type not in cell_feature_subset:
            continue
        features = pd.read_csv(os.path.join(base_path, file_name), index_col=0)
        if feature_type not in _NO_ZSCORE_CELL:
            numeric_cols = features.select_dtypes(include=[np.number]).columns
            numeric_cols = pd.Index([n for n in numeric_cols if n != "CELL_ID"])
            features[numeric_cols] = ((features[numeric_cols] - features[numeric_cols].mean())
                                      / features[numeric_cols].std())
        frames.append(features)
        names.append(feature_type)
    if mode == "split":
        return frames, names
    return pd.concat(frames, axis=1)


def load_drug_features(base_path, drug_feature_subset=None, mode="split"):
    """Load drug views (sorted by DRUG_ID).

    Returns ``(list_of_DataFrame, list_of_view_names)`` when ``mode='split'``,
    otherwise the horizontally concatenated DataFrame.
    """
    frames, names = [], []
    for feature_type, file_name in FEATURE_DRUG_FILES.items():
        if drug_feature_subset is not None and feature_type not in drug_feature_subset:
            continue
        features = pd.read_csv(os.path.join(base_path, file_name), index_col=0)
        numeric_cols = features.select_dtypes(include=[np.number]).columns
        features = features.sort_values(by=["DRUG_ID"], ascending=[True])
        numeric_cols = pd.Index([n for n in numeric_cols if n != "DRUG_ID"])
        if feature_type in _ZSCORE_DRUG:
            features[numeric_cols] = ((features[numeric_cols] - features[numeric_cols].mean())
                                      / features[numeric_cols].std())
        frames.append(features)
        names.append(feature_type)
    if mode == "split":
        return frames, names
    return pd.concat(frames, axis=1)
