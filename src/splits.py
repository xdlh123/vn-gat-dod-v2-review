"""Frozen splits: after sorting by (CELL_ID, DRUG_ID), build the index arrays and
split_hash for the five seeds.

Rules:
- the model and every baseline are forced to read the same index files;
- for entity-disjoint scenarios the training / test entity overlap is asserted to be 0;
- split_hash = SHA256 over the sorted (CELL_ID, DRUG_ID) pairs of the test set.
"""
import hashlib
import json
import os

import numpy as np
import pandas as pd

SEEDS = [0, 42, 256, 3407, 114514]
SCENARIOS = ["random", "cold_cell", "cold_drug", "strict_dual"]


def split_hash(df, test_idx):
    pairs = list(zip(df.iloc[test_idx]["CELL_ID"].astype(str),
                     df.iloc[test_idx]["DRUG_ID"].astype(str)))
    payload = "\n".join(f"{c}\t{d}" for c, d in sorted(pairs))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _val_from_pool(pool, seed, frac=0.1):
    rng = np.random.RandomState(seed + 7919)
    perm = rng.permutation(len(pool))
    n_val = int(round(len(pool) * frac))
    return pool[perm[:n_val]], pool[perm[n_val:]]


def make_random(df, seed, test_frac=0.1, val_frac=0.1):
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(df))
    n = len(df)
    n_test = int(round(n * test_frac))
    n_val = int(round(n * val_frac))
    return perm[n_test + n_val:], perm[n_test:n_test + n_val], perm[:n_test]


def make_cold(df, seed, side="CELL_ID", frac=0.2):
    """side 指定的实体整体留出 20%，训练集删除含留出实体的全部配对。"""
    rng = np.random.RandomState(seed + 1013)
    ids = np.sort(df[side].unique())
    n_hold = int(round(len(ids) * frac))
    holdout = rng.choice(ids, size=n_hold, replace=False)
    test = np.where(df[side].isin(holdout).values)[0]
    pool = np.where(~df[side].isin(holdout).values)[0]
    val, train = _val_from_pool(pool, seed)
    return train, val, test


def make_strict_dual(df, seed, frac=0.2):
    """同时留出 20% 细胞系与 20% 药物；测试集 = 留出细胞 × 留出药物的交叉（笛卡尔积），
    从而训练/测试在细胞与药物两个维度上均零交集。训练集删除含任一留出实体的配对。"""
    rng_c = np.random.RandomState(seed + 2029)
    rng_d = np.random.RandomState(seed + 3037)
    cells = np.sort(df["CELL_ID"].unique())
    drugs = np.sort(df["DRUG_ID"].unique())
    hold_c = rng_c.choice(cells, size=int(round(len(cells) * frac)), replace=False)
    hold_d = rng_d.choice(drugs, size=int(round(len(drugs) * frac)), replace=False)
    m_c = df["CELL_ID"].isin(hold_c).values
    m_d = df["DRUG_ID"].isin(hold_d).values
    test = np.where(m_c & m_d)[0]
    pool = np.where(~(m_c | m_d))[0]
    val, train = _val_from_pool(pool, seed)
    return train, val, test


def _check_disjoint(df, train, val, test, scenario):
    info = {}
    tr_c, te_c = set(df.iloc[train]["CELL_ID"]), set(df.iloc[test]["CELL_ID"])
    tr_d, te_d = set(df.iloc[train]["DRUG_ID"]), set(df.iloc[test]["DRUG_ID"])
    info["cell_overlap"] = len(tr_c & te_c)
    info["drug_overlap"] = len(tr_d & te_d)
    info["n_train_cells"] = len(tr_c)
    info["n_test_cells"] = len(te_c)
    info["n_train_drugs"] = len(tr_d)
    info["n_test_drugs"] = len(te_d)
    if scenario in ("cold_cell", "strict_dual"):
        assert info["cell_overlap"] == 0, f"{scenario}: 训练/测试细胞系有交集 {info['cell_overlap']}"
    if scenario in ("cold_drug", "strict_dual"):
        assert info["drug_overlap"] == 0, f"{scenario}: 训练/测试药物有交集 {info['drug_overlap']}"
    # 验证集实体必须全部落在训练集内（否则 val 也泄漏）
    va_c = set(df.iloc[val]["CELL_ID"])
    va_d = set(df.iloc[val]["DRUG_ID"])
    assert va_c <= tr_c, f"{scenario}: val 细胞系不在 train 内"
    assert va_d <= tr_d, f"{scenario}: val 药物不在 train 内"
    return info


def freeze_all(labels_csv, out_dir, seeds=SEEDS):
    """labels_csv 为已按 (CELL_ID, DRUG_ID) 排序的 DataFrame(带 CELL_ID/DRUG_ID/value 列)。"""
    os.makedirs(out_dir, exist_ok=True)
    manifest = {"source_csv": os.path.basename(labels_csv) if os.path.exists(labels_csv) else labels_csv,
                "n_pairs": int(len(_DF_CACHE["df"])), "seeds": list(seeds), "splits": {}}
    df = _DF_CACHE["df"]
    for scen in SCENARIOS:
        for seed in seeds:
            if scen == "random":
                train, val, test = make_random(df, seed)
            elif scen == "cold_cell":
                train, val, test = make_cold(df, seed, "CELL_ID")
            elif scen == "cold_drug":
                train, val, test = make_cold(df, seed, "DRUG_ID")
            else:
                train, val, test = make_strict_dual(df, seed)
            info = _check_disjoint(df, train, val, test, scen)
            h = split_hash(df, test)
            key = f"{scen}_s{seed}"
            np.savez_compressed(os.path.join(out_dir, key + ".npz"),
                                train=train, val=val, test=test)
            manifest["splits"][key] = {
                "scenario": scen, "seed": seed,
                "n_train": int(len(train)), "n_val": int(len(val)), "n_test": int(len(test)),
                "split_hash": h, **info,
            }
    with open(os.path.join(out_dir, "split_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest


_DF_CACHE = {}


def load_sorted_labels(path):
    df = pd.read_csv(path)
    df = df.sort_values(["CELL_ID", "DRUG_ID"]).reset_index(drop=True)
    _DF_CACHE["df"] = df
    return df


def load_split(out_dir, scenario, seed):
    key = f"{scenario}_s{seed}"
    z = np.load(os.path.join(out_dir, key + ".npz"))
    return z["train"], z["val"], z["test"], _split_hash_of(out_dir, key)


def _split_hash_of(out_dir, key):
    with open(os.path.join(out_dir, "split_manifest.json"), encoding="utf-8") as f:
        return json.load(f)["splits"][key]["split_hash"]


if __name__ == "__main__":
    import sys
    R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.environ.get("VNGAT_DATA", os.path.join(R, "data")), "drug", "new_drugresponse.csv")
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
        os.environ.get("VNGAT_SPLITS", os.path.join(R, "splits")))
    df = load_sorted_labels(csv)
    m = freeze_all(csv, out)
    print(f"n_pairs={m['n_pairs']}")
    for k, v in m["splits"].items():
        print(f"{k:22s} train={v['n_train']:6d} val={v['n_val']:6d} test={v['n_test']:6d} "
              f"cells(tr/te)={v['n_train_cells']}/{v['n_test_cells']} "
              f"drugs(tr/te)={v['n_train_drugs']}/{v['n_test_drugs']} hash={v['split_hash'][:12]}")
