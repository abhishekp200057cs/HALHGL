

# A Hospital-Adaptive Longitudinal Heterogeneous Graph Learning Framework for Multi-Center Medication Recommendation
# HALHGL Framework
 


import os
import pickle
import ast
import re
import time
import json
import random
import torch
import dgl
import dgl.function as fn
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from fpdf import FPDF
from sklearn.metrics import f1_score, jaccard_score, average_precision_score
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from collections import Counter, defaultdict
from itertools import combinations, product
#from dgl.nn import GATConv
#from dgl.nn import GATConv
from dgl.nn import GATv2Conv

from collections import defaultdict
import math



from torch.cuda.amp import autocast, GradScaler
from transformers import get_cosine_schedule_with_warmup


from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neighbors import NearestNeighbors
import pandas as pd
import textwrap
from PIL import Image, ImageDraw, ImageFont




# ---------------------------
# Config / Hyperparameters
# ---------------------------
SEEDS = [42, 43, 44, 45, 46]
#SEEDS = [42, 43]
#SEEDS = [42]
# Edit this list to add/remove hospitals; code will infer count automatically.
#HOSPITAL_IDS = [92, 140, 143, 79, 110, 141, 122, 167, 199, 215, 220]
#HOSPITAL_IDS = [79, 141, 142, 143, 144, 146, 148, 154, 157, 165, 167, 183, 184, 197]

#HOSPITAL_IDS = [92, 79, 122]
#HOSPITAL_IDS = [92, 199]
#HOSPITAL_IDS = [92]

#HOSPITAL_IDS = [79, 141, 142, 143, 144, 146, 148, 154, 157, 165, 167, 183, 184, 197, 198, 199, 202, 206, 208, 215, 217, 224, 92, 199]




HOSPITAL_IDS = [79, 141, 142, 143, 144, 146, 148, 154, 157, 165, 167, 183, 184, 197,
                198, 199, 202, 206, 208, 215, 217, 224, 226, 227, 244, 245, 248, 252,
                256, 259, 264, 268, 269, 271, 272, 275, 277, 279, 280, 281, 282, 283,
                300, 301, 307, 310, 312, 318, 328, 331, 336, 337, 338, 345, 353, 365,
                411, 413, 416, 417, 419, 443, 444, 449, 452, 458, 459, 152, 92, 220,
                188, 181, 195, 171, 110, 176, 122, 420, 243, 140]

DATA_DIR = "data/eicu/handled"
VOCAB_PKL = os.path.join(DATA_DIR, 'vocab.raw.pkl')

# Model hyperparams

NODE_EMB_DIM = 300
#NODE_EMB_DIM = 512
#NODE_EMB_DIM = 384

#GAT_HIDDEN = 384
GAT_HIDDEN = 300
#GAT_HIDDEN = 512
#GAT_HIDDEN = 768


#GAT_HEADS = 2
GAT_HEADS = 2
#GAT_HEADS = 12


TRANS_LAYERS = 2
GAT_LAYERS = 2
#GAT_LAYERS = 3
#GAT_LAYERS = 8

#DROPOUT = 0.1
DROPOUT = 0.1


#NUM_EDGE_TYPES = 9
NUM_EDGE_TYPES = 48
#NUM_EDGE_TYPES = 6
#NUM_EDGE_TYPES = 5
#(do not change NUM_EDGE_TYPES, its how many edge type your Patient Graph Creation create)

##############
#parameters and hyper-parameters values

#EMB_DIM        = 512     # large representation space
#HEADS          = 8       # rich relational capacity
#LAYERS         = 6       # deep reasoning
#DROPOUT        = 0.1     # light regularization
#HYPER_HIDDEN   = 1024    # strong hypernetwork
#HYPER_HIDDEN   = 300
#LOW_RANK       = 64      # hospital residual capacity
#LOW_RANK       = 16


############
#LR = 1e-3
LR = 5e-4
#LR = 6e-4
#WEIGHT_DECAY = 1e-5
WEIGHT_DECAY = 1e-5
#BATCH_SIZE = 64
BATCH_SIZE = 64
#EPOCHS = 50
EPOCHS = 35
#PATIENCE = 30
#PATIENCE = 10
PATIENCE = 10


CHECKPOINT_MODEL = "model_best.pt"

CHECKPOINT_GLOBAL = "model_global.pt"
#checkpoint_path_global=f"model_global_seed_{seed}.pt"


CHECKPOINT_PHASE1 = "model_phase1.pt"
#checkpoint_path_phase1 = CHECKPOINT_PHASE1


# Recommendation threshold
PRED_THRESHOLD = 0.3




###############
### These lines are added to avoid error created in HMTEEncoder while intializing these variables 
DIAG_VOCAB_SIZE = None
PROC_VOCAB_SIZE = None
ICD10_VOCAB_SIZE = None
        
#hosp_vocab_size
HOSP_VOCAB_SIZE = None
####################








####################################################################
####################################################################
# New Longitudinal based PRAUC by Hospital Scale (Global+Finetuning) — v5 (medication-aware)

"""
=============================================================================
MODIFIED compute_prauc_by_hospital_scale  (v5 = v4 + OPTIONAL medication-aware
breakdowns; every existing output is unchanged)
=============================================================================

NEW IN v5 (approved: PRH-R1, PRH-A1, PRH-A3, PRH-B1). All additions are
OPTIONAL arguments appended at the END of the signature. Without them the
function behaves, and returns exactly the same dict, as v4.

PRH-A1  `prior_drug_masks` [N, M]  (from model.compute_prior_drug_mask(g),
        collected during evaluation; 1 = the drug was given in an earlier
        visit). Adds, per scale, metrics split by that mask, over the SAME
        patients as the existing metrics (all-zero-label patients dropped):
          continuation entries (prior = 1) : cont_prauc, cont_f1, cont_recall,
                                             cont_num_positives, cont_num_candidates
          new-start entries    (prior = 0) : new_prauc,  new_f1,  new_recall,
                                             new_num_positives,  new_num_candidates
        (An empty/positive-free subset reports 0.0; the *_num_positives counts
        tell you whether a 0.0 is "no positives" or a real zero score.)
PRH-B1  `prev_meds` [N, M]  (the dataset's E1 prev_meds, collected during
        evaluation). Adds, per scale, a "copy the last visit's medications"
        baseline: 'copy_baseline' = {prauc, f1, jaccard, composite} and
        'composite_gain_over_copy' = model composite - baseline composite.
PRH-A3  print_scale_results prints these extra lines when they are present.
PRH-R1  Documentation / file references / usage example updated.

ALIGNMENT: `prior_drug_masks` and `prev_meds` must be row-aligned with
`filtered_hids` / `probs` / `labels` (same N, same order). If your evaluation
drops rows before calling this function, drop the same rows from the extra
arrays. A length mismatch raises ValueError. This function then applies its own
all-zero-label filtering to the extra arrays together with probs/labels.

WHY: continuing earlier drugs is easy and dominates the micro scores; the
new-start split and the copy baseline show what the model adds beyond that,
per hospital scale.

PRED_THRESHOLD is the project's global recommendation threshold; it must exist
before this file is defined (it is the default of `pred_threshold`).

(The v4 notes below still hold: this module works only on post-processed numpy
outputs and hospital id STRINGS; it touches no graph, encoder, decoder or loss.)
=============================================================================

CHANGES FROM v3 (carried over): FIX 1 (micro metrics filter out all-zero-label
patients, via the shared `_filter_valid_rows()` helper) and FIX 2 (docstring
referencing `PRED_THRESHOLD`); `print_scale_results` otherwise unchanged.
=============================================================================
"""

import os
import numpy as np
import pandas as pd
from collections import defaultdict
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    jaccard_score,
)


# =============================================================================
# MODIFIED compute_prauc_by_hospital_scale   (unchanged from v3)
# =============================================================================

def compute_prauc_by_hospital_scale(
    filtered_hids,
    probs,
    labels,
    data_dir,
    pred_threshold    = PRED_THRESHOLD,
    small_threshold   = 1000,     # configurable (was hardcoded)
    medium_threshold  = 2000,     # configurable (was hardcoded)
    dynamic_thresholds= False,    # if True, use tertiles from data
    verbose           = True,
    prior_drug_masks  = None,     # PRH-A1: [N, M] 1 = drug given in an earlier visit
    prev_meds         = None,     # PRH-B1: [N, M] last past visit's medications
):
    """
    Compute evaluation metrics broken down by hospital scale.

    Preserved from current:
      - Load hospital.csv
      - Map hospital_id → scale via record_num
      - Collect patients per scale
      - Return dict with small/medium/large keys
      - 0.0 for empty scales

    Improvements:
      - Macro PRAUC per scale
         (average over per-hospital PRAUCs within scale)
      - F1 and Jaccard per scale
      - Composite score per scale (0.4*PRAUC + 0.3*F1 + 0.3*Jaccard)
      - Per-hospital PRAUC within each scale
      - num_hospitals and num_patients per scale
      - Skipped patient count (unknown hospital IDs)
      - Configurable scale thresholds
      - Dynamic tertile-based thresholds option
      - FIX 1: micro, macro, and per-hospital metrics now all filter out
        all-zero-label patients CONSISTENTLY within a scale, so they are
        computed over the same patient population and are directly
        comparable to one another.

    Parameters
    ----------
    filtered_hids     : array-like  hospital id per patient
    probs             : np.array    [N, M]  predicted probabilities
    labels            : np.array    [N, M]  ground truth labels
    data_dir          : str         path to directory containing hospital.csv
    pred_threshold    : float       binarization threshold
                                    (default: the project's global
                                    PRED_THRESHOLD -- see FIX 2)
    small_threshold   : int         max record_num for small hospital
    medium_threshold  : int         max record_num for medium hospital
    dynamic_thresholds: bool        if True, compute tertiles from data
    verbose           : bool        print warnings for skipped patients
    prior_drug_masks  : np.array or None  [N, M]  (PRH-A1) row-aligned with
                                    filtered_hids; adds the cont_* / new_*
                                    metrics to every scale
    prev_meds         : np.array or None  [N, M]  (PRH-B1) row-aligned with
                                    filtered_hids; adds 'copy_baseline' and
                                    'composite_gain_over_copy' to every scale

    Returns
    -------
    results : dict with structure:
      {
        'small': {
          'micro_prauc'   : float,
          'macro_prauc'   : float,
          'micro_f1'      : float,
          'micro_jaccard' : float,
          'composite'     : float,
          'num_hospitals' : int,
          'num_patients'  : int,
          'per_hospital'  : {hid: prauc},
          # only if prior_drug_masks is given (PRH-A1):
          'cont_prauc', 'cont_f1', 'cont_recall', 'cont_num_positives',
          'cont_num_candidates', 'new_prauc', 'new_f1', 'new_recall',
          'new_num_positives', 'new_num_candidates',
          # only if prev_meds is given (PRH-B1):
          'copy_baseline': {'prauc','f1','jaccard','composite'},
          'composite_gain_over_copy': float,
        },
        'medium': { ... },
        'large':  { ... },
        'summary': {
          'total_patients'  : int,
          'skipped_patients': int,
          'scale_thresholds': dict,
        }
      }
    """

    # ------------------------------------------------------------------
    # STEP 1: Load hospital.csv
    # ------------------------------------------------------------------
    total_n = len(filtered_hids)
    for _name, _arr in (('prior_drug_masks', prior_drug_masks), ('prev_meds', prev_meds)):
        if _arr is not None and len(_arr) != total_n:
            raise ValueError(
                f"{_name} has {len(_arr)} rows but filtered_hids has {total_n}; "
                f"they must be row-aligned (same N, same order, same filtering).")

    hosp_file = os.path.join(data_dir, "hospital.csv")
    hosp_df   = pd.read_csv(hosp_file)
    hosp_df['hospital_id'] = hosp_df['hospital_id'].astype(str)

    # ------------------------------------------------------------------
    # STEP 2: Determine scale thresholds
    # ------------------------------------------------------------------
    if dynamic_thresholds:
        # Compute tertiles from actual record_num distribution
        record_nums = hosp_df['record_num'].values
        t1 = float(np.percentile(record_nums, 33))
        t2 = float(np.percentile(record_nums, 66))
        small_threshold  = t1
        medium_threshold = t2
        if verbose:
            print(f"  [Hospital Scale] Dynamic thresholds: "
                  f"small≤{t1:.0f}, medium≤{t2:.0f}, large>{t2:.0f}")
    else:
        if verbose:
            print(f"  [Hospital Scale] Thresholds: "
                  f"small≤{small_threshold}, "
                  f"medium≤{medium_threshold}, "
                  f"large>{medium_threshold}")

    # ------------------------------------------------------------------
    # STEP 3: Map hospital_id → scale
    # ------------------------------------------------------------------
    hosp_scale      = {}
    hosp_record_num = {}

    for _, row in hosp_df.iterrows():
        hid = str(row['hospital_id'])
        rec = row['record_num']
        hosp_record_num[hid] = rec
        if rec <= small_threshold:
            hosp_scale[hid] = 'small'
        elif rec <= medium_threshold:
            hosp_scale[hid] = 'medium'
        else:
            hosp_scale[hid] = 'large'

    # ------------------------------------------------------------------
    # STEP 4: Collect patients per scale AND per hospital
    # ------------------------------------------------------------------
    scales = ['small', 'medium', 'large']

    # Per-scale collections
    scale_probs  = {s: [] for s in scales}
    scale_labels = {s: [] for s in scales}
    scale_prior  = {s: [] for s in scales}     # PRH-A1 (only filled if given)
    scale_prev   = {s: [] for s in scales}     # PRH-B1 (only filled if given)

    # Per-hospital collections within each scale
    hosp_probs   = defaultdict(list)
    hosp_labels  = defaultdict(list)
    hosp_to_scale= {}

    skipped      = 0
    total        = len(filtered_hids)

    for i in range(total):
        hid = str(filtered_hids[i])

        if hid not in hosp_scale:
            skipped += 1
            continue

        scale = hosp_scale[hid]
        scale_probs[scale].append(probs[i])
        scale_labels[scale].append(labels[i])
        if prior_drug_masks is not None:
            scale_prior[scale].append(prior_drug_masks[i])
        if prev_meds is not None:
            scale_prev[scale].append(prev_meds[i])

        # Per-hospital collection
        hosp_probs[hid].append(probs[i])
        hosp_labels[hid].append(labels[i])
        hosp_to_scale[hid] = scale

    if skipped > 0 and verbose:
        print(f"  [Hospital Scale] ⚠️  Skipped {skipped}/{total} patients "
              f"(hospital ID not found in hospital.csv)")

    # ------------------------------------------------------------------
    # STEP 5: Compute metrics per scale
    # FIX 1: shared filtering helper so micro / macro / per-hospital all
    # drop all-zero-label patients the same way, within a scale.
    # ------------------------------------------------------------------

    def _filter_valid_rows(p_list, l_list):
        """
        Drops any patient (row) whose label vector is all-zero (no
        positive drugs). Returns (p, l) as numpy arrays, possibly empty.
        Shared by every micro/macro/per-hospital metric below so they
        all operate over the same patient population (FIX 1).
        """
        if len(p_list) == 0:
            return np.array([]), np.array([])
        p = np.array(p_list)
        l = np.array(l_list)
        valid_mask = l.sum(axis=1) > 0
        return p[valid_mask], l[valid_mask]

    def compute_micro_prauc(p_list, l_list):
        """Micro PRAUC, all-zero-label patients filtered (FIX 1)."""
        p, l = _filter_valid_rows(p_list, l_list)
        if len(l) == 0 or l.sum() == 0:
            return 0.0
        return float(average_precision_score(l, p, average='micro'))

    def compute_macro_prauc(hids_in_scale):
        """
        Average PRAUC over hospitals within scale.
        More fair when hospital sizes differ within a scale.
        """
        per_hosp_praucs = []
        for hid in hids_in_scale:
            p, l = _filter_valid_rows(hosp_probs[hid], hosp_labels[hid])
            if len(l) == 0 or l.sum() == 0:
                continue
            try:
                prauc = average_precision_score(l, p, average='micro')
                per_hosp_praucs.append(float(prauc))
            except Exception:
                continue
        return float(np.mean(per_hosp_praucs)) if per_hosp_praucs else 0.0

    def compute_micro_f1(p_list, l_list):
        """Micro F1, all-zero-label patients filtered (FIX 1)."""
        p, l = _filter_valid_rows(p_list, l_list)
        if len(l) == 0 or l.sum() == 0:
            return 0.0
        binarized = (p > pred_threshold).astype(int)
        return float(f1_score(l, binarized, average='micro', zero_division=0))

    def compute_micro_jaccard(p_list, l_list):
        """Micro Jaccard, all-zero-label patients filtered (FIX 1)."""
        p, l = _filter_valid_rows(p_list, l_list)
        if len(l) == 0 or l.sum() == 0:
            return 0.0
        binarized = (p > pred_threshold).astype(int)
        return float(
            jaccard_score(l, binarized, average='micro', zero_division=0)
        )

    def compute_per_hospital(hids_in_scale):
        """Per-hospital PRAUC within a scale, all-zero-label patients filtered."""
        per_hosp = {}
        for hid in hids_in_scale:
            p, l = _filter_valid_rows(hosp_probs[hid], hosp_labels[hid])
            if len(l) == 0 or l.sum() == 0:
                per_hosp[hid] = 0.0
                continue
            try:
                per_hosp[hid] = float(
                    average_precision_score(l, p, average='micro')
                )
            except Exception:
                per_hosp[hid] = 0.0
        return per_hosp

    def _filter_with_extras(p_list, l_list, *extra_lists):
        """
        Same all-zero-label filtering as _filter_valid_rows, applied to extra
        row-aligned arrays as well. Returns (p, l, *extras) as numpy arrays.
        """
        if len(p_list) == 0:
            return (np.array([]), np.array([])) + tuple(np.array([]) for _ in extra_lists)
        p = np.array(p_list)
        l = np.array(l_list)
        valid_mask = l.sum(axis=1) > 0
        extras = tuple(np.array(e)[valid_mask] for e in extra_lists)
        return (p[valid_mask], l[valid_mask]) + extras

    def compute_cont_new_metrics(p_list, l_list, prior_list):
        """
        PRH-A1: metrics on continuation entries (prior = 1) and new-start entries
        (prior = 0), over patients that pass the all-zero-label filter.
        """
        out = {}
        p, l, pr = _filter_with_extras(p_list, l_list, prior_list)
        for name in ('cont', 'new'):
            out[f'{name}_prauc'] = 0.0
            out[f'{name}_f1'] = 0.0
            out[f'{name}_recall'] = 0.0
            out[f'{name}_num_positives'] = 0
            out[f'{name}_num_candidates'] = 0
        if len(l) == 0:
            return out
        is_prior = (pr > 0.5)
        for name, m in (('cont', is_prior), ('new', ~is_prior)):
            pm = p[m]                         # 1-D: all (patient, drug) entries in the group
            lm = (l[m] > 0.5).astype(int)
            n_pos = int(lm.sum())
            out[f'{name}_num_positives']  = n_pos
            out[f'{name}_num_candidates'] = int(lm.size)
            if n_pos == 0:
                continue
            binarized = (pm > pred_threshold).astype(int)
            tp = int(((binarized == 1) & (lm == 1)).sum())
            out[f'{name}_prauc']  = float(average_precision_score(lm, pm))
            out[f'{name}_f1']     = float(f1_score(lm, binarized, zero_division=0))
            out[f'{name}_recall'] = float(tp / n_pos)
        return out

    def compute_copy_baseline(p_list, l_list, prev_list):
        """
        PRH-B1: baseline that predicts exactly the last past visit's drugs.
        (probs are not used; they only drive the row filtering.)
        """
        zeros = {'prauc': 0.0, 'f1': 0.0, 'jaccard': 0.0, 'composite': 0.0}
        p, l, pv = _filter_with_extras(p_list, l_list, prev_list)
        if len(l) == 0 or l.sum() == 0:
            return zeros
        pv = (pv > 0.5).astype(int)
        prauc   = float(average_precision_score(l, pv, average='micro'))
        f1      = float(f1_score(l, pv, average='micro', zero_division=0))
        jaccard = float(jaccard_score(l, pv, average='micro', zero_division=0))
        return {'prauc': prauc, 'f1': f1, 'jaccard': jaccard,
                'composite': 0.4 * prauc + 0.3 * f1 + 0.3 * jaccard}

    # ------------------------------------------------------------------
    # STEP 6: Build results dict
    # ------------------------------------------------------------------
    results = {}

    for scale in scales:
        p_list = scale_probs[scale]
        l_list = scale_labels[scale]

        # Hospitals in this scale
        hids_in_scale = [
            hid for hid, s in hosp_to_scale.items() if s == scale
        ]

        # Metrics -- all now consistently filtered (FIX 1)
        micro_prauc   = compute_micro_prauc(p_list, l_list)
        macro_prauc   = compute_macro_prauc(hids_in_scale)
        micro_f1      = compute_micro_f1(p_list, l_list)
        micro_jaccard = compute_micro_jaccard(p_list, l_list)

        # Composite score (same formula as training val_score)
        composite     = (0.4 * micro_prauc
                         + 0.3 * micro_f1
                         + 0.3 * micro_jaccard)

        # Per-hospital breakdown
        per_hospital  = compute_per_hospital(hids_in_scale)

        results[scale] = {
            'micro_prauc'   : micro_prauc,
            'macro_prauc'   : macro_prauc,
            'micro_f1'      : micro_f1,
            'micro_jaccard' : micro_jaccard,
            'composite'     : composite,
            'num_hospitals' : len(hids_in_scale),
            'num_patients'  : len(p_list),
            'per_hospital'  : per_hospital,
        }

        # PRH-A1: continuation vs new-start breakdown (only if the masks were given)
        if prior_drug_masks is not None:
            results[scale].update(
                compute_cont_new_metrics(p_list, l_list, scale_prior[scale])
            )

        # PRH-B1: "copy the last visit" baseline (only if prev_meds was given)
        if prev_meds is not None:
            base = compute_copy_baseline(p_list, l_list, scale_prev[scale])
            results[scale]['copy_baseline'] = base
            results[scale]['composite_gain_over_copy'] = composite - base['composite']

    # Summary
    results['summary'] = {
        'total_patients'   : total,
        'skipped_patients' : skipped,
        'has_prior_drug_masks' : prior_drug_masks is not None,
        'has_prev_meds'        : prev_meds is not None,
        'scale_thresholds' : {
            'small'  : f"record_num ≤ {small_threshold}",
            'medium' : f"{small_threshold} < record_num ≤ {medium_threshold}",
            'large'  : f"record_num > {medium_threshold}",
        },
    }

    return results


# =============================================================================
# HELPER: PRINT SCALE RESULTS (for use in main)   (unchanged from v3)
# =============================================================================

def print_scale_results(scale_results, phase_label, seed):
    """
    Pretty-prints the full scale results dict.

    Parameters
    ----------
    scale_results : dict  output of compute_prauc_by_hospital_scale
    phase_label   : str
    seed          : int
    """
    print(f"\n  ===== Seed {seed} Hospital Scale Results "
          f"— {phase_label} =====")

    for scale in ['small', 'medium', 'large']:
        r = scale_results[scale]
        print(f"\n  [{scale.upper()}]  "
              f"Hospitals: {r['num_hospitals']}  "
              f"Patients: {r['num_patients']}")
        print(f"    Micro PRAUC   : {r['micro_prauc']:.4f}")
        print(f"    Macro PRAUC   : {r['macro_prauc']:.4f}")
        print(f"    Micro F1      : {r['micro_f1']:.4f}")
        print(f"    Micro Jaccard : {r['micro_jaccard']:.4f}")
        print(f"    Composite     : {r['composite']:.4f}")

        # PRH-A3: medication-aware extras (present only if the inputs were given)
        if 'cont_prauc' in r:
            print(f"    Continuation (prior=1): PRAUC {r['cont_prauc']:.4f}  "
                  f"F1 {r['cont_f1']:.4f}  Recall {r['cont_recall']:.4f}  "
                  f"(positives: {r['cont_num_positives']})")
            print(f"    New-start    (prior=0): PRAUC {r['new_prauc']:.4f}  "
                  f"F1 {r['new_f1']:.4f}  Recall {r['new_recall']:.4f}  "
                  f"(positives: {r['new_num_positives']})")
        if 'copy_baseline' in r:
            cb = r['copy_baseline']
            print(f"    Copy-last-visit baseline: PRAUC {cb['prauc']:.4f}  "
                  f"F1 {cb['f1']:.4f}  Jaccard {cb['jaccard']:.4f}  "
                  f"Composite {cb['composite']:.4f}")
            print(f"    Composite gain over copy: {r['composite_gain_over_copy']:+.4f}")

        # Per-hospital breakdown (sorted by PRAUC)
        if r['per_hospital']:
            print(f"    Per-hospital PRAUC:")
            sorted_hosps = sorted(
                r['per_hospital'].items(),
                key=lambda x: x[1],
                reverse=True,
            )
            for hid, prauc in sorted_hosps:
                print(f"      Hospital {hid:>6} : {prauc:.4f}")

    summary = scale_results.get('summary', {})
    if summary.get('skipped_patients', 0) > 0:
        print(f"\n  ⚠️  Skipped patients: "
              f"{summary['skipped_patients']} / "
              f"{summary['total_patients']}")

    print("  " + "=" * 50)


# =============================================================================
# USAGE EXAMPLE (in main.py)   — 2-phase naming
# =============================================================================
"""
# In main() after evaluate_checkpoint (2-phase: backbone → hospital adaptation).
#
# Your evaluation loop (the one that produces p2_hids / p2_probs / p2_labels)
# should ALSO collect, row-aligned with those arrays:
#   prior_drug_mask = model.compute_prior_drug_mask(g)   # [B, M]  (PRH-A1)
#   prev_meds                                             # [B, M]  (PRH-B1; collate_batch's
#                                                         #  3rd element, i.e. batch[2])
# using the loader's 5-tuple (g, labels, prev_meds, hids, indices), and the same
# row filtering (if any) that is applied to hids / probs / labels.

from prauc_by_hospital_scale_v5 import (
    compute_prauc_by_hospital_scale,
    print_scale_results,
)

# ---- Phase 2 (final, hospital-adapted) ----
scale_results_p2 = compute_prauc_by_hospital_scale(
    filtered_hids     = p2_hids,
    probs             = p2_probs,
    labels            = p2_labels,
    data_dir          = DATA_DIR,
    pred_threshold    = PRED_THRESHOLD,
    small_threshold   = 1000,
    medium_threshold  = 2000,
    dynamic_thresholds= False,
    verbose           = True,
    prior_drug_masks  = p2_prior,    # optional (PRH-A1)
    prev_meds         = p2_prev,     # optional (PRH-B1)
)
print_scale_results(scale_results_p2, "Phase2_HospitalAdaptation", seed)

# ---- Phase 1 (global backbone, for comparison) ----
scale_results_p1 = compute_prauc_by_hospital_scale(
    filtered_hids     = p1_hids,
    probs             = p1_probs,
    labels            = p1_labels,
    data_dir          = DATA_DIR,
    pred_threshold    = PRED_THRESHOLD,
    small_threshold   = 1000,
    medium_threshold  = 2000,
    dynamic_thresholds= False,
    verbose           = True,
    prior_drug_masks  = p1_prior,
    prev_meds         = p1_prev,
)
print_scale_results(scale_results_p1, "Phase1_GlobalBackbone", seed)

# Access specific metrics:
small_prauc   = scale_results_p2['small']['micro_prauc']
medium_prauc  = scale_results_p2['medium']['micro_prauc']
large_prauc   = scale_results_p2['large']['micro_prauc']
small_new_prauc = scale_results_p2['small']['new_prauc']            # needs prior_drug_masks
small_gain      = scale_results_p2['small']['composite_gain_over_copy']   # needs prev_meds

# Store in results JSON (matches main.py's 2-phase result dicts):
results_json_phase1[f"seed_{seed}"]["scale_prauc"] = scale_results_p1
results_json_phase2[f"seed_{seed}"]["scale_prauc"] = scale_results_p2
"""

# New Longitudinal based PRAUC by Hospital Scale (Global+Finetuning) — v5
####################################################################
####################################################################


class Voc:
    def __init__(self, name):
        self.name = name
        self.idx2word = []
        self.word2idx = {}
        self.word_cnt = {}

    def add_word(self, word):
        if word not in self.word2idx:
            self.idx2word.append(word)
            self.word2idx[word] = len(self.idx2word) - 1
            self.word_cnt[word] = 1
        else:
            self.word_cnt[word] += 1
            
            

# ---------------------------
# Utilities
# ---------------------------
def _safe_load_pickle(path):
    with open(path, 'rb') as f:
        return pickle.load(f)




######################################################
######################################################
######################################################
# New Longitudinal based Patient Graph Construction
# (v5 = v4 [CHANGES 1-8,10] + MEDICATION INFORMATION [A1,B1-B6,C1-C7,D1-D3,E1,S1-S3,F1-F4]
#  + I1 [is_pad flag for the decoder-v7 node-level cross-attention])
"""
=============================================================================
NEW LONGITUDINAL PATIENT GRAPH DATASET  —  v5
=============================================================================

v4 changes 1-8 and 10 are RETAINED unchanged (heterograph, directional
relations, diag ontology, NPMI + hospital blend, informative weights,
O(k) recurrence chain, memoized parsing, Time2Vec features, per-relation
min-max weight normalization). CHANGE 9 stays skipped.

-----------------------------------------------------------------------
NEW IN v5 — MEDICATION INFORMATION (approved IDs)
-----------------------------------------------------------------------
LEAKAGE RULE (applies to everything below): the CURRENT visit's medications
are the prediction target. Medication nodes / edges / features are built
ONLY from visits with visit_index < current visit. The current visit's
med_ids, num_meds, med_overlap_prev and drug_id_num are forced to empty/0.

A1  New node type 'med'  (one node per unique medication prescribed in the
    patient's PAST visits).
B1-B6 'med' node features: token_primary (= med_id + 1, 0 is padding),
    visit_count, visits_since_first, visits_since_last, is_recurring,
    freq (decay-weighted prescription count, log1p), hosp_prev, idf,
    in_last_visit, t2v, importance.
C1  med -member_of-> visit  /  visit -contains_med-> med   (decayed, sum)
C2  med recurrence O(k) chain + reach-to-first (+ reverse relations)
C3a current diag -indicates-> past med  /  med -indicated_by-> diag
    weight = P(med | diag)
C4  med <-> med NPMI (global + hospital-local blend, via pmi_blend_alpha)
C5  current proc leaf -indicates-> past med / reverse, weight = P(med | proc)
C6  hospital -broadcasts_to-> med / med -broadcast_from-> hospital
C7  ('med','self','med') self loops
D1  visit node feature 'num_meds'            (0 for current visit)
D2  visit node feature 'med_overlap_prev'    (Jaccard with previous visit,
                                              0 for current visit)
D3  all med-derived visit features zeroed / masked for the current visit
E1  __getitem__ now also returns `prev_med` (MED_SIZE multi-hot of the last
    PAST visit's meds).  SIGNATURE CHANGE: (g, label, prev_med, hid, idx);
    collate_batch returns (graph, labels, prev_meds, hids, indices).
S1  build_global_idf  -> adds 'med', 'med_df', 'N'
S2  build_hospital_stats -> adds per-hospital 'med_prev', 'med_cnt'
S3  build_med_cooccurrence (new) -> raw COUNTS for diag->med, proc->med,
    med-med (global + per hospital). Counts (not probabilities) are stored
    so leave-one-out (loo_stats=True) can remove the current training
    sample's own label contribution at lookup time.
F1  med ids parsed + cached per visit in _get_parsed_history
F2  inert dummy med node when the patient has no prior medications
F3  ALL_CANONICAL_ETYPES / num_nodes_dict extended (identical metagraph
    for every sample, keeps dgl.batch happy — see v4 HOTFIX 1)
F4  _get_parsed_history looks rows up by (subject_id, hadm_id) instead of
    by the stored dataframe index (row_idx), removing the index-alignment
    risk when self.df is a reset_index'ed subset of the dataframe that
    patient_history was built from.
H1  (HIST-A/A2) optional `history_df` constructor argument: the FULL
    dataframe (train+val+test) that patient_history was built from. Visit
    rows for history are looked up there, so a visit that lives in ANOTHER
    split is no longer silently dropped (visit-level splits). Sampling
    (__len__/__getitem__/label) still uses `dataframe`. The
    (subject_id, hadm_id) lookup is built once per history_df and shared
    by every dataset via a class-level cache keyed by id(history_df).
H2  (HIST-B) fail fast: with `history_df` given, a visit listed in
    patient_history but absent from history_df raises ValueError. Without
    `history_df` the old skip is kept but a warning with a count is issued.
H3  (HIST-C1) policy: earlier visits' medications from ANY split are valid
    history input (past meds are known at inference time); only the
    CURRENT visit's meds are the label (never used as input).

I1  (decoder v7 support) every 'diag', 'proc', 'med' and 'visit' node now
    carries `is_pad`: 1.0 for the inert DUMMY node (the patient has no
    diagnoses / procedures / prior medications) and 0.0 for every real
    node. The v7 decoder cross-attends over the encoder's per-node
    embeddings of diag/proc/visit and masks `is_pad` nodes, so a
    placeholder never competes with real evidence (dummy proc nodes are
    very common: many admissions have no procedures). Purely additive: no
    existing feature, edge, label or return value changes, and node
    ordering is unchanged (row i of g.nodes[ntype] = row i of the
    encoder's per-type embedding, which is what the decoder's `node_out`
    must be aligned to).

NODES (6 types): DIAG / DIAG_CAT / PROC_LEVEL / MED / VISIT / HOSPITAL
=============================================================================
"""

import warnings
import math
import ast
import re
import numpy as np
import torch
import dgl
from collections import Counter, defaultdict
from itertools import combinations, product
from torch.utils.data import Dataset


# =============================================================================
# PARSING HELPERS  (unchanged from v4, + parse_med_ids / _unique_med_ids)
# =============================================================================

def parse_field(raw):
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        return [str(x).strip() for x in raw if x is not None]
    try:
        if isinstance(raw, np.ndarray):
            return [str(x).strip() for x in raw.tolist() if x is not None]
    except Exception:
        pass
    if isinstance(raw, str):
        s = raw.strip()
        if s == "" or s.lower() in ("nan", "none"):
            return []
        quoted = re.findall(r"'([^']*)'", s)
        if quoted:
            return [q.strip() for q in quoted if q.strip() != ""]
        try:
            val = ast.literal_eval(s)
            if isinstance(val, (list, tuple)):
                return [str(x).strip() for x in val if x is not None]
        except Exception:
            pass
        return [x.strip() for x in s.split(',') if x.strip()]
    return [str(raw).strip()]


def normalize_med_token(m):
    if m is None:
        return None
    try:
        f = float(str(m).strip())
        return int(f) if f.is_integer() else f
    except Exception:
        return str(m).strip()


def parse_med_ids(raw_med, vocab_med):
    """F1 helper. Exactly the label-parsing logic of v4 STEP 3, factored out
    so that the label, the per-visit history cache and every statistics
    builder all map raw drug tokens to ids IDENTICALLY."""
    tokens = parse_field(raw_med)
    tokens_norm = [normalize_med_token(m) for m in tokens if m is not None]
    ids = []
    for m in tokens_norm:
        if m in vocab_med:
            ids.append(vocab_med[m]); continue
        if str(m) in vocab_med:
            ids.append(vocab_med[str(m)]); continue
        try:
            if isinstance(m, int) and float(m) in vocab_med:
                ids.append(vocab_med[float(m)])
        except Exception:
            pass
    return ids


def _unique_med_ids(raw_med, vocab_med, med_size=None):
    """Sorted unique med ids, optionally restricted to 0 <= id < med_size."""
    ids = parse_med_ids(raw_med, vocab_med)
    if med_size is not None:
        ids = [m for m in ids if 0 <= m < med_size]
    return sorted(set(ids))


def parse_diag_group(raw_group_str):
    s = str(raw_group_str).strip()
    codes = [c.strip() for c in s.split(',') if c.strip()]
    return codes


def diag_group_key(codes):
    return tuple(sorted(codes))


def parse_diag_field(raw_diag):
    tokens = parse_field(raw_diag)
    groups = []
    for tok in tokens:
        codes = parse_diag_group(tok)
        if codes:
            groups.append(codes)
    return groups


def parse_proc_hierarchy(raw_proc_str):
    s = str(raw_proc_str).strip()
    levels = [lvl.strip() for lvl in s.split('|') if lvl.strip()]
    return levels


def parse_proc_field(raw_proc):
    tokens = parse_field(raw_proc)
    chains = []
    for tok in tokens:
        levels = parse_proc_hierarchy(tok)
        if levels:
            chains.append(levels)
    return chains


def proc_path_key(chain, level_idx):
    return tuple(chain[:level_idx + 1])


# =============================================================================
# CHANGE 3 — diagnosis ontology helper (unchanged)
# =============================================================================

def icd9_category(code):
    """
    'V05.9' -> 'V05' (V/E codes: keep first 4 chars)
    '250.02' -> '250' (numeric codes: keep first 3 chars, the ICD9 category)
    """
    c = str(code).strip().upper()
    if not c:
        return 'UNK_CAT'
    if c[0] in ('V', 'E'):
        return c[:4] if len(c) >= 4 else c
    return c[:3] if len(c) >= 3 else c


# =============================================================================
# VOCAB PRE-COMPUTATION (unchanged from v4)
# NOTE: vocab['med'] is NOT built here (as in v4) — it is expected to be
# provided by the caller, with values = label index in 0..MED_SIZE-1.
# =============================================================================

def build_diag_proc_vocab(dataframe, vocab=None):
    vocab = vocab if vocab is not None else {}
    vocab.setdefault('diag_group', {})
    vocab.setdefault('diag_code', {})
    vocab.setdefault('diag_cat', {})
    vocab.setdefault('proc_path', {})
    vocab.setdefault('proc_text', {})

    def _get_or_add(d, key):
        if key not in d:
            d[key] = len(d) + 1
        return d[key]

    observed_max_codes = 1

    for _, row in dataframe.iterrows():
        groups = parse_diag_field(row.get('icd9_code', []))
        for g in groups:
            observed_max_codes = max(observed_max_codes, len(g))
            gk = diag_group_key(g)
            _get_or_add(vocab['diag_group'], gk)
            for code in g:
                _get_or_add(vocab['diag_code'], code)
            _get_or_add(vocab['diag_cat'], icd9_category(gk[0]))

        chains = parse_proc_field(row.get('pro_code', []))
        for chain in chains:
            for li in range(len(chain)):
                path = proc_path_key(chain, li)
                _get_or_add(vocab['proc_path'], path)
                _get_or_add(vocab['proc_text'], chain[li])

    return vocab, observed_max_codes


# =============================================================================
# CHANGE 4 — NPMI (unchanged) + count-based NPMI helper (new, used by C4)
# =============================================================================

def _npmi(p_ab, p_a, p_b, eps=1e-8):
    pmi = math.log((p_ab + eps) / (p_a * p_b + eps))
    denom = -math.log(p_ab + eps)
    if denom <= 0:
        return 0.0
    return max(pmi / denom, 0.0)   # clip negative association, bounded [0,1]


def _npmi_from_counts(c_ab, c_a, c_b, N):
    """NPMI from raw counts (needed so leave-one-out can adjust the counts
    before the probabilities are formed)."""
    if N <= 0 or c_ab <= 0 or c_a <= 0 or c_b <= 0:
        return 0.0
    return _npmi(c_ab / N, c_a / N, c_b / N)


def build_global_pmi(dataframe, vocab, node_type='diag'):
    """CHANGE 4a (unchanged)."""
    co_occur = defaultdict(int)
    marginal = defaultdict(int)
    N = len(dataframe)
    if N == 0:
        return {}

    for _, row in dataframe.iterrows():
        if node_type == 'diag':
            groups = parse_diag_field(row.get('icd9_code', []))
            ids = list(set(
                vocab['diag_group'][diag_group_key(g)]
                for g in groups if diag_group_key(g) in vocab['diag_group']
            ))
        else:
            chains = parse_proc_field(row.get('pro_code', []))
            ids = list(set(
                vocab['proc_path'][tuple(chain)]
                for chain in chains if tuple(chain) in vocab['proc_path']
            ))
        for i in ids:
            marginal[i] += 1
        for a, b in combinations(sorted(ids), 2):
            co_occur[(a, b)] += 1

    pmi_dict = {}
    for (a, b), cnt in co_occur.items():
        p_ab = cnt / N
        p_a = marginal[a] / N
        p_b = marginal[b] / N
        w = _npmi(p_ab, p_a, p_b)
        if w > 0.0:
            pmi_dict[(a, b)] = w
            pmi_dict[(b, a)] = w
    return pmi_dict


def build_hospital_pmi(dataframe, vocab, node_type='diag', hospital_col='hospital_id'):
    """CHANGE 4b (unchanged)."""
    out = {}
    for hid, grp in dataframe.groupby(hospital_col):
        out[str(hid)] = build_global_pmi(grp, vocab, node_type=node_type)
    return out


# =============================================================================
# S1 — global IDF, now also for medications
# =============================================================================

def build_global_idf(dataframe, vocab, med_size=None):
    """
    v4 behaviour for 'diag' / 'proc' is unchanged. S1 adds:
      'med'    : {med_id: log(N / (df + 1))}
      'med_df' : {med_id: #visits containing it}   (raw counts, for LOO)
      'N'      : number of visits in `dataframe`   (for LOO)
    """
    N = len(dataframe)
    df_diag = defaultdict(int)
    df_proc = defaultdict(int)
    df_med = defaultdict(int)
    vocab_med = vocab.get('med', {})

    for _, row in dataframe.iterrows():
        groups = parse_diag_field(row.get('icd9_code', []))
        diag_ids = set(
            vocab['diag_group'][diag_group_key(g)]
            for g in groups if diag_group_key(g) in vocab['diag_group']
        )
        for d in diag_ids:
            df_diag[d] += 1

        chains = parse_proc_field(row.get('pro_code', []))
        proc_ids = set()
        for chain in chains:
            for li in range(len(chain)):
                path = proc_path_key(chain, li)
                if path in vocab['proc_path']:
                    proc_ids.add(vocab['proc_path'][path])
        for p in proc_ids:
            df_proc[p] += 1

        for m in _unique_med_ids(row.get('drug_id', []), vocab_med, med_size):
            df_med[m] += 1

    idf_diag = {i: math.log(N / (df + 1)) for i, df in df_diag.items()}
    idf_proc = {i: math.log(N / (df + 1)) for i, df in df_proc.items()}
    idf_med = {i: math.log(N / (df + 1)) for i, df in df_med.items()}
    return {'diag': idf_diag, 'proc': idf_proc,
            'med': idf_med, 'med_df': dict(df_med), 'N': N}


# =============================================================================
# S2 — hospital stats, now also per-hospital medication prevalence
# =============================================================================

def build_hospital_stats(dataframe, vocab, med_size=None):
    """
    v4 behaviour unchanged. S2 adds per hospital:
      'med_prev' : {med_id: #visits with med / total_visits}
      'med_cnt'  : {med_id: #visits with med}   (raw counts, for LOO)
    """
    hosp_groups = dataframe.groupby('hospital_id')
    stats = {}
    vocab_med = vocab.get('med', {})

    for hid, grp in hosp_groups:
        N_h = len(grp)
        diag_cnt = defaultdict(int)
        proc_cnt = defaultdict(int)
        med_cnt = defaultdict(int)
        all_drugs = []

        for _, row in grp.iterrows():
            groups = parse_diag_field(row.get('icd9_code', []))
            diag_ids = set(
                vocab['diag_group'][diag_group_key(g)]
                for g in groups if diag_group_key(g) in vocab['diag_group']
            )
            for d in diag_ids:
                diag_cnt[d] += 1

            chains = parse_proc_field(row.get('pro_code', []))
            proc_ids = set()
            for chain in chains:
                for li in range(len(chain)):
                    path = proc_path_key(chain, li)
                    if path in vocab['proc_path']:
                        proc_ids.add(vocab['proc_path'][path])
            for p in proc_ids:
                proc_cnt[p] += 1

            for m in _unique_med_ids(row.get('drug_id', []), vocab_med, med_size):
                med_cnt[m] += 1

            drug_num = row.get('drug_id_num', 0)
            if drug_num:
                all_drugs.append(float(drug_num))

        diag_prev = {d: cnt / N_h for d, cnt in diag_cnt.items()}
        proc_prev = {p: cnt / N_h for p, cnt in proc_cnt.items()}
        med_prev = {m: cnt / N_h for m, cnt in med_cnt.items()}

        stats[str(hid)] = {
            'diag_prev': diag_prev,
            'proc_prev': proc_prev,
            'med_prev': med_prev,
            'med_cnt': dict(med_cnt),
            'total_visits': N_h,
            'avg_drug_num': float(np.mean(all_drugs)) if all_drugs else 0.0,
            'drug_diversity': len(all_drugs) / max(N_h, 1),
            'diag_diversity': len(diag_cnt) / max(N_h, 1),
            'proc_diversity': len(proc_cnt) / max(N_h, 1),
        }

    return stats


def build_patient_history(dataframe):
    """Unchanged from v4."""
    history = defaultdict(list)
    for row_idx, row in dataframe.iterrows():
        sid = str(row['subject_id'])
        haid = int(row['hadm_id'])
        history[sid].append({'hadm_id': haid, 'row_idx': row_idx})

    for sid in history:
        history[sid] = sorted(history[sid], key=lambda x: x['hadm_id'])
        for visit_index, entry in enumerate(history[sid]):
            entry['visit_index'] = visit_index

    return dict(history)


# =============================================================================
# CHANGE 5a — ontology conditional probs (unchanged)
# =============================================================================

def build_ontology_conditional_probs(dataframe, vocab):
    df_proc_path = defaultdict(int)
    df_diag_group = defaultdict(int)
    df_diag_cat = defaultdict(int)

    for _, row in dataframe.iterrows():
        groups = parse_diag_field(row.get('icd9_code', []))
        group_keys = set(diag_group_key(g) for g in groups)
        cats_seen = set()
        for gk in group_keys:
            df_diag_group[gk] += 1
            cats_seen.add(icd9_category(gk[0]))
        for cat in cats_seen:
            df_diag_cat[cat] += 1

        chains = parse_proc_field(row.get('pro_code', []))
        paths_seen = set()
        for chain in chains:
            for li in range(len(chain)):
                paths_seen.add(proc_path_key(chain, li))
        for p in paths_seen:
            df_proc_path[p] += 1

    proc_cond = {}
    for path, cnt in df_proc_path.items():
        if len(path) == 1:
            continue
        parent = path[:-1]
        parent_cnt = df_proc_path.get(parent, 0)
        proc_cond[path] = (cnt / parent_cnt) if parent_cnt > 0 else 1.0

    diag_cond = {}
    for gk, cnt in df_diag_group.items():
        cat = icd9_category(gk[0])
        cat_cnt = df_diag_cat.get(cat, 0)
        diag_cond[gk] = (cnt / cat_cnt) if cat_cnt > 0 else 1.0

    return {'proc': proc_cond, 'diag': diag_cond}


# =============================================================================
# S3 — medication co-occurrence COUNTS (new)
# =============================================================================

def build_med_cooccurrence(dataframe, vocab, med_size=None, hospital_col='hospital_id'):
    """
    Raw same-visit co-occurrence counts, all over `dataframe` (use train_df):
      'N'            : #visits
      'diag_cnt'     : {diag_group_id: #visits}
      'proc_cnt'     : {proc_leaf_path_id: #visits}
      'med_cnt'      : {med_id: #visits}
      'diag_med_cnt' : {(diag_group_id, med_id): #visits}
      'proc_med_cnt' : {(proc_leaf_path_id, med_id): #visits}
      'med_med_cnt'  : {(a, b): #visits}, a < b
      'hosp'         : {hospital_id_str: {'N', 'med_cnt', 'med_med_cnt'}}

    Probabilities / NPMI are formed at lookup time inside the Dataset, so
    that leave-one-out (loo_stats=True) can subtract the current training
    sample's own contribution first.
    """
    vocab_med = vocab.get('med', {})
    diag_cnt = defaultdict(int)
    proc_cnt = defaultdict(int)
    med_cnt = defaultdict(int)
    diag_med_cnt = defaultdict(int)
    proc_med_cnt = defaultdict(int)
    med_med_cnt = defaultdict(int)
    hosp = {}
    N = 0
    has_hosp = hospital_col in dataframe.columns

    for _, row in dataframe.iterrows():
        N += 1
        meds = _unique_med_ids(row.get('drug_id', []), vocab_med, med_size)  # sorted

        groups = parse_diag_field(row.get('icd9_code', []))
        d_ids = set(
            vocab['diag_group'][diag_group_key(g)]
            for g in groups if diag_group_key(g) in vocab['diag_group']
        )
        chains = parse_proc_field(row.get('pro_code', []))
        p_ids = set(
            vocab['proc_path'][tuple(chain)]
            for chain in chains if tuple(chain) in vocab['proc_path']
        )

        for d in d_ids:
            diag_cnt[d] += 1
        for p in p_ids:
            proc_cnt[p] += 1
        for m in meds:
            med_cnt[m] += 1
        for d in d_ids:
            for m in meds:
                diag_med_cnt[(d, m)] += 1
        for p in p_ids:
            for m in meds:
                proc_med_cnt[(p, m)] += 1
        for a, b in combinations(meds, 2):
            med_med_cnt[(a, b)] += 1

        if has_hosp:
            hid = str(row[hospital_col])
            h = hosp.setdefault(hid, {'N': 0, 'med_cnt': defaultdict(int),
                                      'med_med_cnt': defaultdict(int)})
            h['N'] += 1
            for m in meds:
                h['med_cnt'][m] += 1
            for a, b in combinations(meds, 2):
                h['med_med_cnt'][(a, b)] += 1

    for hid in hosp:
        hosp[hid]['med_cnt'] = dict(hosp[hid]['med_cnt'])
        hosp[hid]['med_med_cnt'] = dict(hosp[hid]['med_med_cnt'])

    return {
        'N': N,
        'diag_cnt': dict(diag_cnt),
        'proc_cnt': dict(proc_cnt),
        'med_cnt': dict(med_cnt),
        'diag_med_cnt': dict(diag_med_cnt),
        'proc_med_cnt': dict(proc_med_cnt),
        'med_med_cnt': dict(med_med_cnt),
        'hosp': hosp,
    }


# =============================================================================
# CHANGE 8 — Time2Vec-style features (unchanged)
# =============================================================================

def time2vec_features(t, k=8):
    t = float(t)
    out = np.zeros(k, dtype=np.float32)
    out[0] = t * 0.1
    for i in range(1, k):
        omega = 1.0 / (10000 ** ((i - 1) / max(1, (k - 2))))
        out[i] = math.sin(t * omega)
    return out


# =============================================================================
# MAIN DATASET CLASS
# =============================================================================

class PatientGraphDataset(Dataset):
    """
    Longitudinal Heterogeneous Patient Graph Dataset -- v5.

    Node types: 'diag', 'diag_cat', 'proc', 'med' (A1), 'visit', 'hospital'.

    loo_stats: set True ONLY for a dataset whose rows are part of the
    dataframe that the med statistics (global_idf, hospital_stats,
    med_cooc) were computed on (i.e. the TRAIN dataset). It removes the
    current sample's own label from every medication statistic at lookup
    time. Use False for validation / test datasets.

    history_df: optional FULL dataframe (all splits) that `patient_history`
    was built from. Strongly recommended with visit-level splits. If None,
    history rows are looked up in `dataframe` only (old behaviour; visits in
    other splits are skipped with a warning).
    """

    # H1/A2: id(original history_df) -> (original_df, reset_df, lookup)
    # The original df is stored so its id cannot be reused while cached.
    _HISTORY_CACHE = {}

    def __init__(
        self,
        dataframe,
        vocab,
        med_size,
        hospital_id,
        global_pmi_diag,
        global_pmi_proc,
        hospital_pmi_diag,
        hospital_pmi_proc,
        global_idf,
        hospital_stats,
        patient_history,
        ontology_cond_probs,
        med_cooc,                   # S3 — output of build_med_cooccurrence
        max_codes_per_diag,
        decay_lambda=0.3,
        pmi_blend_alpha=0.5,
        time2vec_dim=8,
        loo_stats=False,            # leave-one-out for med statistics
        history_df=None,            # H1 — full (all-split) dataframe
    ):
        self.df = dataframe.reset_index(drop=True)
        self.vocab = vocab
        self.MED_SIZE = med_size
        self.hospital_id = str(hospital_id)
        self.global_pmi_diag = global_pmi_diag
        self.global_pmi_proc = global_pmi_proc
        self.hospital_pmi_diag = hospital_pmi_diag or {}
        self.hospital_pmi_proc = hospital_pmi_proc or {}
        self.global_idf = global_idf
        self.hospital_stats = hospital_stats
        self.patient_history = patient_history
        self.ontology_cond_probs = ontology_cond_probs or {'proc': {}, 'diag': {}}
        self.med_cooc = med_cooc or {}
        self.max_codes_per_diag = max(1, int(max_codes_per_diag))
        self.decay_lambda = decay_lambda
        self.pmi_blend_alpha = pmi_blend_alpha
        self.time2vec_dim = time2vec_dim
        self.loo_stats = bool(loo_stats)

        self.vocab.setdefault('hospital', {})
        self.vocab.setdefault('diag_cat', {})

        self._parsed_cache = {}                    # CHANGE 7
        # H1/H2: history rows come from history_df when provided
        self._strict_history = history_df is not None
        self._missing_history_visits = 0
        self._warned_missing_history = False
        if history_df is not None:
            self._hist_df, self._row_lookup = self._get_shared_history(history_df)
        else:
            self._hist_df = self.df
            self._row_lookup = self._build_row_lookup()  # F4

    def __len__(self):
        return len(self.df)

    # -------------------------------------------------------------------
    # F4 — (subject_id, hadm_id) -> positional row in self.df
    # -------------------------------------------------------------------
    @staticmethod
    def _lookup_from_df(df):
        lookup = {}
        sids = df['subject_id'].astype(str).tolist()
        hadms = df['hadm_id'].astype(int).tolist()
        for pos, (s, h) in enumerate(zip(sids, hadms)):
            lookup.setdefault((s, h), pos)
        return lookup

    def _build_row_lookup(self):
        return self._lookup_from_df(self.df)

    # H1/A2 — build (reset_df, lookup) ONCE per history_df, share across datasets
    @classmethod
    def _get_shared_history(cls, history_df):
        key = id(history_df)
        hit = cls._HISTORY_CACHE.get(key)
        if hit is not None and hit[0] is history_df:
            return hit[1], hit[2]
        reset_df = history_df.reset_index(drop=True)
        lookup = cls._lookup_from_df(reset_df)
        cls._HISTORY_CACHE[key] = (history_df, reset_df, lookup)
        return reset_df, lookup

    @classmethod
    def clear_history_cache(cls):
        """Call between seeds to release the cached full dataframe."""
        cls._HISTORY_CACHE.clear()

    # -------------------------------------------------------------------
    # CHANGE 7 + F1 + F4 — parse each patient's history once
    # -------------------------------------------------------------------
    def _get_parsed_history(self, sid):
        if sid in self._parsed_cache:
            return self._parsed_cache[sid]

        vocab_med = self.vocab.get('med', {})
        all_visits = self.patient_history.get(sid, [])
        parsed = []
        for v_entry in all_visits:
            v_ord_idx = v_entry['visit_index']
            pos = self._row_lookup.get((sid, int(v_entry['hadm_id'])))
            if pos is None:
                # H2: visit in patient_history but not in the lookup df
                if self._strict_history:
                    raise ValueError(
                        f"[PatientGraphDataset] visit (subject_id={sid}, "
                        f"hadm_id={int(v_entry['hadm_id'])}) is in "
                        f"patient_history but not in history_df. "
                        f"patient_history and history_df must be built from "
                        f"the same dataframe."
                    )
                self._missing_history_visits += 1
                if not self._warned_missing_history:
                    self._warned_missing_history = True
                    warnings.warn(
                        "[PatientGraphDataset] history visits missing from "
                        "this dataset's dataframe are being skipped (first: "
                        f"subject_id={sid}, hadm_id={int(v_entry['hadm_id'])}). "
                        "With visit-level splits pass history_df=<full df>.",
                        RuntimeWarning,
                    )
                continue
            v_row = self._hist_df.iloc[pos]

            raw_diag = v_row.get('icd9_code', [])
            raw_proc = v_row.get('pro_code', [])
            raw_med = v_row.get('drug_id', [])
            drug_id_num = float(v_row.get('drug_id_num', 0) or 0)
            attri_score = float(v_row.get('attri', 0) or 0)

            parsed.append({
                'hadm_id': v_entry['hadm_id'],
                'visit_index': v_ord_idx,
                'diag_groups': parse_diag_field(raw_diag),
                'proc_chains': parse_proc_field(raw_proc),
                'med_ids': _unique_med_ids(raw_med, vocab_med, self.MED_SIZE),   # F1
                'drug_id_num': drug_id_num,
                'attri_score': attri_score,
            })

        self._parsed_cache[sid] = parsed
        return parsed

    # -------------------------------------------------------------------
    # CORE ITEM BUILDER
    # -------------------------------------------------------------------
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        sid = str(row['subject_id'])
        curr_hid = int(row['hadm_id'])

        vocab_diag_group = self.vocab.get('diag_group', {})
        vocab_diag_code = self.vocab.get('diag_code', {})
        vocab_diag_cat = self.vocab.get('diag_cat', {})
        vocab_proc_path = self.vocab.get('proc_path', {})
        vocab_proc_text = self.vocab.get('proc_text', {})
        vocab_hospital = self.vocab.get('hospital', {})
        vocab_med = self.vocab.get('med', {})

        # ---- STEP 1: locate current visit (fail fast) ----
        all_visits = self.patient_history.get(sid, [])
        curr_visit_idx = None
        for i, v in enumerate(all_visits):
            if v['hadm_id'] == curr_hid:
                curr_visit_idx = i
                break
        if curr_visit_idx is None:
            raise ValueError(
                f"[PatientGraphDataset] curr_hid={curr_hid} not found in "
                f"patient_history for subject_id={sid}. Data-alignment "
                f"problem between `dataframe` and `patient_history`. "
                f"Refusing to silently fall back to visit_index=0."
            )

        # ---- STEP 3 (moved up): label ids of the CURRENT visit ----
        # Used for the label and ONLY for leave-one-out correction of
        # statistics — never to create nodes/edges/features.
        med_ids = parse_med_ids(row.get('drug_id', []), vocab_med)
        cur_med_set = set(m for m in med_ids if 0 <= m < self.MED_SIZE)
        loo = self.loo_stats

        # ---- STEP 2: slice the memoized parse (CHANGE 7) + med fields ----
        # D1 / D2 / D3: med-derived visit info; ALL ZERO for the current
        # visit (its meds are the target).
        parsed_all = self._get_parsed_history(sid)
        visit_data = []
        prev_med_set = set()
        for pv in parsed_all:
            vi = pv['visit_index']
            if vi > curr_visit_idx:
                break
            is_curr = (pv['hadm_id'] == curr_hid)
            meds_v = [] if is_curr else list(pv['med_ids'])
            mset = set(meds_v)
            if (not is_curr) and mset and prev_med_set:
                overlap = len(mset & prev_med_set) / len(mset | prev_med_set)
            else:
                overlap = 0.0
            visit_data.append({
                'hadm_id': pv['hadm_id'],
                'visit_index': vi,
                'is_current': is_curr,
                'diag_groups': pv['diag_groups'],
                'proc_chains': pv['proc_chains'],
                'med_ids': meds_v,                                   # [] for current
                'num_meds': 0.0 if is_curr else float(len(meds_v)),  # D1/D3
                'med_overlap_prev': overlap,                         # D2/D3
                'drug_id_num': 0.0 if is_curr else pv['drug_id_num'],
                'attri_score': pv['attri_score'],
                'visits_from_current': curr_visit_idx - vi,
            })
            prev_med_set = mset
        num_visits = len(visit_data)

        past_visit_data = [vd for vd in visit_data if not vd['is_current']]
        last_past_vi = past_visit_data[-1]['visit_index'] if past_visit_data else None

        # ---- STEP 4: longitudinal registries ----
        diag_history = defaultdict(list)
        proc_history = defaultdict(list)
        med_history = defaultdict(list)       # med_id -> [visit_index] (PAST visits only)
        for vd in visit_data:
            vi = vd['visit_index']
            for g in vd['diag_groups']:
                diag_history[diag_group_key(g)].append(vi)
            for chain in vd['proc_chains']:
                for li in range(len(chain)):
                    proc_history[proc_path_key(chain, li)].append(vi)
        for vd in past_visit_data:
            for m in vd['med_ids']:
                med_history[m].append(vd['visit_index'])

        h_stats = self.hospital_stats.get(self.hospital_id, {})
        idf_diag = self.global_idf.get('diag', {})
        idf_proc = self.global_idf.get('proc', {})
        hosp_diag_p = h_stats.get('diag_prev', {})
        hosp_proc_p = h_stats.get('proc_prev', {})

        # ---- med statistic lookups (S1 / S2) with optional leave-one-out ----
        idf_med_plain = self.global_idf.get('med', {})
        med_df_g = self.global_idf.get('med_df', {})
        N_glob = self.global_idf.get('N', 0)
        hosp_med_prev_plain = h_stats.get('med_prev', {})
        hosp_med_cnt = h_stats.get('med_cnt', {})
        N_h_stat = h_stats.get('total_visits', 0)

        def med_idf(m):
            if loo:
                n = N_glob - 1
                df = med_df_g.get(m, 0) - (1 if m in cur_med_set else 0)
                return math.log(n / (df + 1)) if (df > 0 and n > 0) else 0.0
            return idf_med_plain.get(m, 0.0)

        def med_hprev(m):
            if loo:
                n = N_h_stat - 1
                c = hosp_med_cnt.get(m, 0) - (1 if m in cur_med_set else 0)
                return (max(c, 0) / n) if n > 0 else 0.0
            return hosp_med_prev_plain.get(m, 0.0)

        curr_visit_data = next((vd for vd in visit_data if vd['is_current']), None)
        if curr_visit_data is None and visit_data:
            curr_visit_data = visit_data[-1]

        curr_diag_cnt = Counter()
        curr_proc_cnt = Counter()
        if curr_visit_data:
            for g in curr_visit_data['diag_groups']:
                curr_diag_cnt[diag_group_key(g)] += 1
            for chain in curr_visit_data['proc_chains']:
                for li in range(len(chain)):
                    curr_proc_cnt[proc_path_key(chain, li)] += 1

        # =====================================================================
        # STEP 5: NODE CONSTRUCTION
        # =====================================================================
        diag_feats = defaultdict(list)
        diagcat_feats = defaultdict(list)
        proc_feats = defaultdict(list)
        med_feats = defaultdict(list)          # A1
        visit_feats = defaultdict(list)
        hosp_feats = defaultdict(list)

        diag_node_map = {}
        diagcat_node_map = {}
        proc_node_map = {}
        med_node_map = {}                      # med_id -> local node index
        visit_node_map = {}

        PAD_SECONDARY = [0] * self.max_codes_per_diag

        # ---- DIAG + DIAG_CAT nodes ----
        all_diag_keys = list(diag_history.keys())
        group_key_to_codes = {}
        for vd in visit_data:
            for g in vd['diag_groups']:
                gk = diag_group_key(g)
                if gk not in group_key_to_codes:
                    group_key_to_codes[gk] = g

        for gk in all_diag_keys:
            group_id = vocab_diag_group.get(gk, 0)
            codes = group_key_to_codes.get(gk, list(gk))
            representative_code = gk[0]
            primary_vid = vocab_diag_code.get(representative_code, 0)

            secondary_ids = [vocab_diag_code.get(c, 0) for c in codes if c != representative_code]
            secondary_ids = secondary_ids[:self.max_codes_per_diag]
            secondary_ids = secondary_ids + [0] * (self.max_codes_per_diag - len(secondary_ids))

            appearances = diag_history[gk]
            vc = len(appearances)
            first_vi = min(appearances)
            last_vi = max(appearances)
            vsl = curr_visit_idx - last_vi

            diag_node_map[gk] = len(diag_feats['token_primary'])
            diag_feats['token_primary'].append(primary_vid)
            diag_feats['token_secondary'].append(secondary_ids)
            diag_feats['freq'].append(float(curr_diag_cnt.get(gk, 0)))
            diag_feats['idf'].append(idf_diag.get(group_id, 0.0))
            diag_feats['hosp_prev'].append(hosp_diag_p.get(group_id, 0.0))
            diag_feats['is_recurring'].append(1.0 if vc > 1 else 0.0)
            diag_feats['is_new'].append(1.0 if first_vi == curr_visit_idx else 0.0)
            diag_feats['visit_count'].append(float(vc))
            diag_feats['visits_since_first'].append(float(curr_visit_idx - first_vi))
            diag_feats['visits_since_last'].append(float(vsl))
            diag_feats['num_codes'].append(float(len(codes)))
            diag_feats['importance'].append(1.0)
            diag_feats['t2v'].append(time2vec_features(vsl, self.time2vec_dim))
            diag_feats['is_pad'].append(0.0)                                   # I1

            cat = icd9_category(representative_code)
            if cat not in diagcat_node_map:
                diagcat_node_map[cat] = len(diagcat_feats['token_primary'])
                diagcat_feats['token_primary'].append(vocab_diag_cat.get(cat, 0))
                diagcat_feats['freq'].append(0.0)
                diagcat_feats['importance'].append(1.3)
            diagcat_feats['freq'][diagcat_node_map[cat]] += 1.0

        if len(diag_feats['token_primary']) == 0:
            diag_node_map[('__dummy__',)] = 0
            diag_feats['token_primary'].append(0)
            diag_feats['token_secondary'].append(list(PAD_SECONDARY))
            diag_feats['freq'].append(0.0)
            diag_feats['idf'].append(0.0)
            diag_feats['hosp_prev'].append(0.0)
            diag_feats['is_recurring'].append(0.0)
            diag_feats['is_new'].append(1.0)
            diag_feats['visit_count'].append(1.0)
            diag_feats['visits_since_first'].append(0.0)
            diag_feats['visits_since_last'].append(0.0)
            diag_feats['num_codes'].append(0.0)
            diag_feats['importance'].append(1.0)
            diag_feats['t2v'].append(time2vec_features(0.0, self.time2vec_dim))
            diag_feats['is_pad'].append(1.0)                                   # I1 (dummy)

            diagcat_node_map['UNK_CAT'] = 0
            diagcat_feats['token_primary'].append(0)
            diagcat_feats['freq'].append(1.0)
            diagcat_feats['importance'].append(1.0)

        # ---- PROC_LEVEL nodes ----
        all_proc_paths = list(proc_history.keys())
        path_ever_leaf = defaultdict(bool)
        for vd in visit_data:
            for chain in vd['proc_chains']:
                leaf_path = proc_path_key(chain, len(chain) - 1)
                path_ever_leaf[leaf_path] = True

        for path in all_proc_paths:
            path_id = vocab_proc_path.get(path, 0)
            level_text = path[-1]
            text_vid = vocab_proc_text.get(level_text, 0)

            appearances = proc_history[path]
            vc = len(appearances)
            first_vi = min(appearances)
            last_vi = max(appearances)
            vsl = curr_visit_idx - last_vi
            level_idx = float(len(path) - 1)
            is_leaf = 1.0 if path_ever_leaf.get(path, False) else 0.0
            is_root = 1.0 if len(path) == 1 else 0.0
            importance = 1.2 + (level_idx * 0.2)

            proc_node_map[path] = len(proc_feats['token_primary'])
            proc_feats['token_primary'].append(text_vid)
            proc_feats['freq'].append(float(curr_proc_cnt.get(path, 0)))
            proc_feats['idf'].append(idf_proc.get(path_id, 0.0))
            proc_feats['hosp_prev'].append(hosp_proc_p.get(path_id, 0.0))
            proc_feats['is_recurring'].append(1.0 if vc > 1 else 0.0)
            proc_feats['is_new'].append(1.0 if first_vi == curr_visit_idx else 0.0)
            proc_feats['visit_count'].append(float(vc))
            proc_feats['visits_since_first'].append(float(curr_visit_idx - first_vi))
            proc_feats['visits_since_last'].append(float(vsl))
            proc_feats['level_index'].append(level_idx)
            proc_feats['is_leaf'].append(is_leaf)
            proc_feats['is_root'].append(is_root)
            proc_feats['importance'].append(importance)
            proc_feats['t2v'].append(time2vec_features(vsl, self.time2vec_dim))
            proc_feats['is_pad'].append(0.0)                                   # I1

        # ---- MED nodes (A1, B1-B6) — PAST visits only ----
        for m in sorted(med_history.keys()):
            appearances = med_history[m]
            vc = len(appearances)
            first_vi = min(appearances)
            last_vi = max(appearances)
            vsl = curr_visit_idx - last_vi
            decayed_count = sum(
                math.exp(-self.decay_lambda * float(curr_visit_idx - a)) for a in appearances
            )

            med_node_map[m] = len(med_feats['token_primary'])
            med_feats['token_primary'].append(int(m) + 1)                       # B1 (0 = pad)
            med_feats['freq'].append(decayed_count)                             # B2
            med_feats['idf'].append(med_idf(m))                                 # B4
            med_feats['hosp_prev'].append(med_hprev(m))                         # B3
            med_feats['is_recurring'].append(1.0 if vc > 1 else 0.0)           # B1
            med_feats['visit_count'].append(float(vc))                          # B1
            med_feats['visits_since_first'].append(float(curr_visit_idx - first_vi))  # B1
            med_feats['visits_since_last'].append(float(vsl))                   # B1
            med_feats['in_last_visit'].append(                                  # B5
                1.0 if (last_past_vi is not None and last_past_vi in appearances) else 0.0)
            med_feats['importance'].append(1.4)                                 # B6
            med_feats['t2v'].append(time2vec_features(vsl, self.time2vec_dim))  # B6
            med_feats['is_pad'].append(0.0)                                     # I1

        if len(med_feats['token_primary']) == 0:
            # F2: inert dummy med node (not registered in med_node_map, so it
            # gets no edges except its self loop)
            med_feats['token_primary'].append(0)
            med_feats['freq'].append(0.0)
            med_feats['idf'].append(0.0)
            med_feats['hosp_prev'].append(0.0)
            med_feats['is_recurring'].append(0.0)
            med_feats['visit_count'].append(0.0)
            med_feats['visits_since_first'].append(0.0)
            med_feats['visits_since_last'].append(0.0)
            med_feats['in_last_visit'].append(0.0)
            med_feats['importance'].append(1.0)
            med_feats['t2v'].append(time2vec_features(0.0, self.time2vec_dim))
            med_feats['is_pad'].append(1.0)                                     # I1 (dummy)

        # ---- VISIT nodes ----
        for vd in visit_data:
            vi = vd['visit_index']
            is_curr = 1.0 if vd['is_current'] else 0.0
            vfc = float(vd['visits_from_current'])
            ord_decay = math.exp(-self.decay_lambda * vfc)

            visit_node_map[vi] = len(visit_feats['token_primary'])
            visit_feats['token_primary'].append(0)
            visit_feats['freq'].append(ord_decay)
            visit_feats['is_new'].append(is_curr)
            visit_feats['visit_count'].append(float(num_visits))
            visit_feats['visits_since_first'].append(float(vi))
            visit_feats['visits_since_last'].append(vfc)
            visit_feats['level_index'].append(vd['attri_score'])
            visit_feats['importance'].append(2.0 if is_curr else 1.5)
            visit_feats['t2v'].append(time2vec_features(vfc, self.time2vec_dim))
            visit_feats['num_meds'].append(vd['num_meds'])                     # D1
            visit_feats['med_overlap_prev'].append(vd['med_overlap_prev'])     # D2
            visit_feats['is_pad'].append(0.0)                                  # I1

        # ---- HOSPITAL node (single node, unchanged) ----
        hosp_vocab_id = vocab_hospital.get(self.hospital_id, 0)
        hosp_size = float(h_stats.get('total_visits', 0))
        hosp_avg_drug = h_stats.get('avg_drug_num', 0.0)
        hosp_drug_div = h_stats.get('drug_diversity', 0.0)
        hosp_diag_div = h_stats.get('diag_diversity', 0.0)
        hosp_proc_div = h_stats.get('proc_diversity', 0.0)

        hospital_local_idx = 0
        hosp_feats['token_primary'].append(hosp_vocab_id)
        hosp_feats['freq'].append(math.log1p(hosp_size))
        hosp_feats['idf'].append(hosp_drug_div)
        hosp_feats['hosp_prev'].append(hosp_diag_div)
        hosp_feats['is_recurring'].append(hosp_proc_div)
        hosp_feats['is_new'].append(0.0)
        hosp_feats['visit_count'].append(hosp_size)
        hosp_feats['visits_since_first'].append(hosp_avg_drug)
        hosp_feats['visits_since_last'].append(0.0)
        hosp_feats['importance'].append(3.0)
        hosp_feats['t2v'].append(np.zeros(self.time2vec_dim, dtype=np.float32))

        if len(proc_feats['token_primary']) == 0:
            proc_node_map[('__dummy__',)] = 0
            proc_feats['token_primary'].append(0)
            proc_feats['freq'].append(0.0)
            proc_feats['idf'].append(0.0)
            proc_feats['hosp_prev'].append(0.0)
            proc_feats['is_recurring'].append(0.0)
            proc_feats['is_new'].append(0.0)
            proc_feats['visit_count'].append(0.0)
            proc_feats['visits_since_first'].append(0.0)
            proc_feats['visits_since_last'].append(0.0)
            proc_feats['level_index'].append(0.0)
            proc_feats['is_leaf'].append(0.0)
            proc_feats['is_root'].append(0.0)
            proc_feats['importance'].append(1.0)
            proc_feats['t2v'].append(time2vec_features(0.0, self.time2vec_dim))
            proc_feats['is_pad'].append(1.0)                                   # I1 (dummy)

        if len(visit_feats['token_primary']) == 0:
            visit_node_map[0] = 0
            visit_feats['token_primary'].append(0)
            visit_feats['freq'].append(1.0)
            visit_feats['is_new'].append(1.0)
            visit_feats['visit_count'].append(1.0)
            visit_feats['visits_since_first'].append(0.0)
            visit_feats['visits_since_last'].append(0.0)
            visit_feats['level_index'].append(0.0)
            visit_feats['importance'].append(2.0)
            visit_feats['t2v'].append(time2vec_features(0.0, self.time2vec_dim))
            visit_feats['num_meds'].append(0.0)
            visit_feats['med_overlap_prev'].append(0.0)
            visit_feats['is_pad'].append(1.0)                                  # I1 (dummy)

        # =====================================================================
        # STEP 6: EDGE CONSTRUCTION
        # edge_acc: {canonical_etype: {(u, v): weight}}
        # =====================================================================
        edge_acc = defaultdict(dict)

        def add_max(etype, u, v, w):
            if u == v and etype[0] == etype[2]:
                return
            d = edge_acc[etype]
            key = (u, v)
            if key not in d or d[key] < w:
                d[key] = float(w)

        def add_sum(etype, u, v, w):
            if u == v and etype[0] == etype[2]:
                return
            d = edge_acc[etype]
            key = (u, v)
            d[key] = d.get(key, 0.0) + float(w)

        curr_diag_keys_set = set()
        if curr_visit_data:
            for g in curr_visit_data['diag_groups']:
                curr_diag_keys_set.add(diag_group_key(g))
        curr_diag_keys = [gk for gk in curr_diag_keys_set if gk in diag_node_map]

        curr_proc_leaf_paths = set()
        if curr_visit_data:
            for chain in curr_visit_data['proc_chains']:
                if chain:
                    curr_proc_leaf_paths.add(proc_path_key(chain, len(chain) - 1))
        curr_proc_leaf_paths = [p for p in curr_proc_leaf_paths if p in proc_node_map]

        # ---- diag<->diag PMI (unchanged) ----
        etype_diag_pmi = ('diag', 'pmi_co_occurs', 'diag')
        hosp_pmi_d = self.hospital_pmi_diag.get(self.hospital_id, {})
        for a, b in combinations(curr_diag_keys, 2):
            u, v = diag_node_map[a], diag_node_map[b]
            a_id, b_id = vocab_diag_group.get(a), vocab_diag_group.get(b)
            if a_id is None or b_id is None:
                continue
            key = (min(a_id, b_id), max(a_id, b_id))
            w_global = self.global_pmi_diag.get(key, 0.0)
            w_local = hosp_pmi_d.get(key, w_global)
            w = self.pmi_blend_alpha * w_global + (1 - self.pmi_blend_alpha) * w_local
            if w <= 0.0:
                continue
            add_max(etype_diag_pmi, u, v, w)
            add_max(etype_diag_pmi, v, u, w)

        # ---- proc<->proc PMI (unchanged) ----
        etype_proc_pmi = ('proc', 'pmi_co_occurs', 'proc')
        hosp_pmi_p = self.hospital_pmi_proc.get(self.hospital_id, {})
        for a, b in combinations(curr_proc_leaf_paths, 2):
            u, v = proc_node_map[a], proc_node_map[b]
            a_id, b_id = vocab_proc_path.get(a), vocab_proc_path.get(b)
            if a_id is None or b_id is None:
                continue
            key = (min(a_id, b_id), max(a_id, b_id))
            w_global = self.global_pmi_proc.get(key, 0.0)
            w_local = hosp_pmi_p.get(key, w_global)
            w = self.pmi_blend_alpha * w_global + (1 - self.pmi_blend_alpha) * w_local
            if w <= 0.0:
                continue
            add_max(etype_proc_pmi, u, v, w)
            add_max(etype_proc_pmi, v, u, w)

        # ---- diag<->proc leaf (unchanged) ----
        etype_diag_proc = ('diag', 'co_occurs_with', 'proc')
        etype_proc_diag = ('proc', 'co_occurs_with', 'diag')
        for a, b in product(curr_diag_keys, curr_proc_leaf_paths):
            u, v = diag_node_map[a], proc_node_map[b]
            fi, fj = curr_diag_cnt.get(a, 1), curr_proc_cnt.get(b, 1)
            w = math.sqrt(fi * fj)
            add_max(etype_diag_proc, u, v, w)
            add_max(etype_proc_diag, v, u, w)

        # ---- proc ontology (unchanged) ----
        etype_proc_child = ('proc', 'child_of', 'proc')
        etype_proc_parent = ('proc', 'parent_of', 'proc')
        proc_cond = self.ontology_cond_probs.get('proc', {})
        seen_paths_for_ontology = set()
        for vd in visit_data:
            for chain in vd['proc_chains']:
                for li in range(1, len(chain)):
                    child_path = proc_path_key(chain, li)
                    if child_path in seen_paths_for_ontology:
                        continue
                    seen_paths_for_ontology.add(child_path)
                    parent_path = child_path[:-1]
                    if child_path not in proc_node_map or parent_path not in proc_node_map:
                        continue
                    u, v = proc_node_map[child_path], proc_node_map[parent_path]
                    w = proc_cond.get(child_path, 1.0)
                    add_max(etype_proc_child, u, v, w)
                    add_max(etype_proc_parent, v, u, w)

        # ---- diag ontology (unchanged) ----
        etype_diag_child_cat = ('diag', 'child_of_category', 'diag_cat')
        etype_diag_cat_parent = ('diag_cat', 'category_of', 'diag')
        diag_cond = self.ontology_cond_probs.get('diag', {})
        for gk in all_diag_keys:
            if gk not in diag_node_map:
                continue
            cat = icd9_category(gk[0])
            if cat not in diagcat_node_map:
                continue
            u, v = diag_node_map[gk], diagcat_node_map[cat]
            w = diag_cond.get(gk, 1.0)
            add_max(etype_diag_child_cat, u, v, w)
            add_max(etype_diag_cat_parent, v, u, w)

        # ---- diag/proc -> visit membership (unchanged) ----
        etype_diag_member = ('diag', 'member_of', 'visit')
        etype_visit_has_diag = ('visit', 'contains_diag', 'diag')
        etype_proc_member = ('proc', 'member_of', 'visit')
        etype_visit_has_proc = ('visit', 'contains_proc', 'proc')

        # ---- C1: med -> visit membership (PAST visits only) ----
        etype_med_member = ('med', 'member_of', 'visit')
        etype_visit_has_med = ('visit', 'contains_med', 'med')

        for vd in visit_data:
            vi = vd['visit_index']
            vfc = float(curr_visit_idx - vi)
            w_decay = math.exp(-self.decay_lambda * vfc)
            if vi not in visit_node_map:
                continue
            v_node = visit_node_map[vi]

            for g in vd['diag_groups']:
                gk = diag_group_key(g)
                if gk in diag_node_map:
                    u = diag_node_map[gk]
                    add_sum(etype_diag_member, u, v_node, w_decay)
                    add_sum(etype_visit_has_diag, v_node, u, w_decay)

            for chain in vd['proc_chains']:
                for li in range(len(chain)):
                    path = proc_path_key(chain, li)
                    if path in proc_node_map:
                        u = proc_node_map[path]
                        add_sum(etype_proc_member, u, v_node, w_decay)
                        add_sum(etype_visit_has_proc, v_node, u, w_decay)

            for m in vd['med_ids']:          # [] for the current visit (D3)
                if m in med_node_map:
                    u = med_node_map[m]
                    add_sum(etype_med_member, u, v_node, w_decay)
                    add_sum(etype_visit_has_med, v_node, u, w_decay)

        # ---- visit temporal chain (unchanged) ----
        etype_precedes = ('visit', 'precedes', 'visit')
        etype_follows = ('visit', 'follows', 'visit')
        sorted_vis = sorted(visit_node_map.keys())
        for i in range(1, len(sorted_vis)):
            prev_vi, curr_vi = sorted_vis[i - 1], sorted_vis[i]
            u, v = visit_node_map[prev_vi], visit_node_map[curr_vi]
            gap = float(curr_vi - prev_vi)
            w = math.exp(-self.decay_lambda * gap)
            add_max(etype_precedes, u, v, w)
            add_max(etype_follows, v, u, w)

        # ---- CHANGE 6 recurrence (diag/proc) + C2 (med) ----
        etype_recur_chain_dv = ('diag', 'recurs_chain_to_visit', 'visit')
        etype_recur_chain_vd = ('visit', 'recurs_chain_from_diag', 'diag')
        etype_recur_first_dv = ('diag', 'recurs_since_first_to_visit', 'visit')
        etype_recur_first_vd = ('visit', 'recurs_since_first_from_diag', 'diag')

        etype_recur_chain_pv = ('proc', 'recurs_chain_to_visit', 'visit')
        etype_recur_chain_vp = ('visit', 'recurs_chain_from_proc', 'proc')
        etype_recur_first_pv = ('proc', 'recurs_since_first_to_visit', 'visit')
        etype_recur_first_vp = ('visit', 'recurs_since_first_from_proc', 'proc')

        etype_recur_chain_mv = ('med', 'recurs_chain_to_visit', 'visit')
        etype_recur_chain_vm = ('visit', 'recurs_chain_from_med', 'med')
        etype_recur_first_mv = ('med', 'recurs_since_first_to_visit', 'visit')
        etype_recur_first_vm = ('visit', 'recurs_since_first_from_med', 'med')

        def add_recurrence_chain(appearances, node_local_idx,
                                  chain_dv, chain_vd, first_dv, first_vd):
            occ = sorted(set(appearances))
            if len(occ) <= 1:
                return
            for i in range(1, len(occ)):
                vi_a, vi_b = occ[i - 1], occ[i]
                if vi_a not in visit_node_map or vi_b not in visit_node_map:
                    continue
                gap = float(vi_b - vi_a)
                w = 1.0 / math.log1p(gap + 1)
                u, v = visit_node_map[vi_a], visit_node_map[vi_b]
                add_sum(chain_dv, node_local_idx, v, w)
                add_sum(chain_vd, u, node_local_idx, w)
            vi_first, vi_last = occ[0], occ[-1]
            if vi_first in visit_node_map and vi_last in visit_node_map:
                total_gap = float(vi_last - vi_first)
                w_first = 1.0 / math.log1p(total_gap + 1)
                u_first, v_last = visit_node_map[vi_first], visit_node_map[vi_last]
                add_sum(first_dv, node_local_idx, v_last, w_first)
                add_sum(first_vd, u_first, node_local_idx, w_first)

        for gk, appearances in diag_history.items():
            if gk in diag_node_map:
                add_recurrence_chain(
                    appearances, diag_node_map[gk],
                    etype_recur_chain_dv, etype_recur_chain_vd,
                    etype_recur_first_dv, etype_recur_first_vd,
                )
        for path, appearances in proc_history.items():
            if path in proc_node_map:
                add_recurrence_chain(
                    appearances, proc_node_map[path],
                    etype_recur_chain_pv, etype_recur_chain_vp,
                    etype_recur_first_pv, etype_recur_first_vp,
                )
        for m, appearances in med_history.items():      # C2
            if m in med_node_map:
                add_recurrence_chain(
                    appearances, med_node_map[m],
                    etype_recur_chain_mv, etype_recur_chain_vm,
                    etype_recur_first_mv, etype_recur_first_vm,
                )

        # ---- C3a: CURRENT diag -> PAST med, weight = P(med | diag) ----
        # ---- C5 : CURRENT proc leaf -> PAST med, weight = P(med | proc) ----
        mc = self.med_cooc
        diag_cnt_g = mc.get('diag_cnt', {})
        proc_cnt_g = mc.get('proc_cnt', {})
        diag_med_cnt_g = mc.get('diag_med_cnt', {})
        proc_med_cnt_g = mc.get('proc_med_cnt', {})

        etype_diag_ind_med = ('diag', 'indicates', 'med')
        etype_med_ind_by_diag = ('med', 'indicated_by', 'diag')
        etype_proc_ind_med = ('proc', 'indicates', 'med')
        etype_med_ind_by_proc = ('med', 'indicated_by', 'proc')

        if med_node_map:
            for gk in curr_diag_keys:
                d_id = vocab_diag_group.get(gk)
                if d_id is None:
                    continue
                # the current row is in the stats df when loo -> its diag counted once
                d_total = diag_cnt_g.get(d_id, 0) - (1 if loo else 0)
                if d_total <= 0:
                    continue
                u = diag_node_map[gk]
                for m, m_node in med_node_map.items():
                    c = diag_med_cnt_g.get((d_id, m), 0) - (1 if (loo and m in cur_med_set) else 0)
                    if c <= 0:
                        continue
                    w = c / d_total
                    add_max(etype_diag_ind_med, u, m_node, w)
                    add_max(etype_med_ind_by_diag, m_node, u, w)

            for pth in curr_proc_leaf_paths:
                p_id = vocab_proc_path.get(pth)
                if p_id is None:
                    continue
                p_total = proc_cnt_g.get(p_id, 0) - (1 if loo else 0)
                if p_total <= 0:
                    continue
                u = proc_node_map[pth]
                for m, m_node in med_node_map.items():
                    c = proc_med_cnt_g.get((p_id, m), 0) - (1 if (loo and m in cur_med_set) else 0)
                    if c <= 0:
                        continue
                    w = c / p_total
                    add_max(etype_proc_ind_med, u, m_node, w)
                    add_max(etype_med_ind_by_proc, m_node, u, w)

        # ---- C4: med <-> med NPMI among PAST meds (global + hospital blend) ----
        etype_med_pmi = ('med', 'pmi_co_occurs', 'med')
        med_cnt_g = mc.get('med_cnt', {})
        med_med_cnt_g = mc.get('med_med_cnt', {})
        N_g = mc.get('N', 0) - (1 if loo else 0)
        hd = mc.get('hosp', {}).get(self.hospital_id, {})
        med_cnt_h = hd.get('med_cnt', {})
        med_med_cnt_h = hd.get('med_med_cnt', {})
        N_hh = hd.get('N', 0) - (1 if loo else 0)

        if len(med_node_map) >= 2 and med_med_cnt_g:
            for a, b in combinations(sorted(med_node_map.keys()), 2):
                c_ab_g = med_med_cnt_g.get((a, b), 0)
                if c_ab_g <= 0:
                    continue          # never co-prescribed in training -> no edge
                a_in = loo and (a in cur_med_set)
                b_in = loo and (b in cur_med_set)
                both = a_in and b_in
                w_global = _npmi_from_counts(
                    c_ab_g - (1 if both else 0),
                    med_cnt_g.get(a, 0) - (1 if a_in else 0),
                    med_cnt_g.get(b, 0) - (1 if b_in else 0),
                    N_g,
                )
                w_local = _npmi_from_counts(
                    med_med_cnt_h.get((a, b), 0) - (1 if both else 0),
                    med_cnt_h.get(a, 0) - (1 if a_in else 0),
                    med_cnt_h.get(b, 0) - (1 if b_in else 0),
                    N_hh,
                )
                if w_local <= 0.0:
                    w_local = w_global     # same fallback rule as diag/proc (v4)
                w = self.pmi_blend_alpha * w_global + (1 - self.pmi_blend_alpha) * w_local
                if w <= 0.0:
                    continue
                u, v = med_node_map[a], med_node_map[b]
                add_max(etype_med_pmi, u, v, w)
                add_max(etype_med_pmi, v, u, w)

        # ---- hospital <-> visit, typicality-weighted (unchanged) ----
        etype_hosp_owns = ('hospital', 'owns', 'visit')
        etype_visit_owned = ('visit', 'owned_by', 'hospital')
        for vd in visit_data:
            vi = vd['visit_index']
            if vi not in visit_node_map:
                continue
            v_node = visit_node_map[vi]
            prevs = []
            for g in vd['diag_groups']:
                gid = vocab_diag_group.get(diag_group_key(g))
                if gid is not None:
                    prevs.append(hosp_diag_p.get(gid, 0.0))
            for chain in vd['proc_chains']:
                for li in range(len(chain)):
                    pid = vocab_proc_path.get(proc_path_key(chain, li))
                    if pid is not None:
                        prevs.append(hosp_proc_p.get(pid, 0.0))
            w_typicality = max(float(np.mean(prevs)) if prevs else 0.01, 0.01)
            add_max(etype_hosp_owns, hospital_local_idx, v_node, w_typicality)
            add_max(etype_visit_owned, v_node, hospital_local_idx, w_typicality)

        # ---- hospital -> diag/proc/med context broadcast ----
        etype_hosp_bcast_diag = ('hospital', 'broadcasts_to', 'diag')
        etype_diag_bcast_from = ('diag', 'broadcast_from', 'hospital')
        etype_hosp_bcast_proc = ('hospital', 'broadcasts_to', 'proc')
        etype_proc_bcast_from = ('proc', 'broadcast_from', 'hospital')
        etype_hosp_bcast_med = ('hospital', 'broadcasts_to', 'med')     # C6
        etype_med_bcast_from = ('med', 'broadcast_from', 'hospital')    # C6

        for gk in all_diag_keys:
            if gk not in diag_node_map:
                continue
            d_node = diag_node_map[gk]
            g_id = vocab_diag_group.get(gk, 0)
            h_prev = hosp_diag_p.get(g_id, 0.0)
            last_vi = max(diag_history[gk])
            recency_decay = math.exp(-self.decay_lambda * float(curr_visit_idx - last_vi))
            w = max(h_prev, 0.01) * recency_decay
            add_max(etype_hosp_bcast_diag, hospital_local_idx, d_node, w)
            add_max(etype_diag_bcast_from, d_node, hospital_local_idx, w)

        for path in all_proc_paths:
            if path not in proc_node_map:
                continue
            p_node = proc_node_map[path]
            p_id = vocab_proc_path.get(path, 0)
            h_prev = hosp_proc_p.get(p_id, 0.0)
            last_vi = max(proc_history[path])
            recency_decay = math.exp(-self.decay_lambda * float(curr_visit_idx - last_vi))
            w = max(h_prev, 0.01) * recency_decay
            add_max(etype_hosp_bcast_proc, hospital_local_idx, p_node, w)
            add_max(etype_proc_bcast_from, p_node, hospital_local_idx, w)

        for m, m_node in med_node_map.items():                          # C6
            h_prev = med_hprev(m)
            last_vi = max(med_history[m])
            recency_decay = math.exp(-self.decay_lambda * float(curr_visit_idx - last_vi))
            w = max(h_prev, 0.01) * recency_decay
            add_max(etype_hosp_bcast_med, hospital_local_idx, m_node, w)
            add_max(etype_med_bcast_from, m_node, hospital_local_idx, w)

        # ---- self loops per node type (C7: + 'med') ----
        n_diag = len(diag_feats['token_primary'])
        n_diagcat = len(diagcat_feats['token_primary'])
        n_proc = len(proc_feats['token_primary'])
        n_med = len(med_feats['token_primary'])
        n_visit = len(visit_feats['token_primary'])
        for ntype, count in [('diag', n_diag), ('diag_cat', n_diagcat),
                              ('proc', n_proc), ('med', n_med),
                              ('visit', n_visit), ('hospital', 1)]:
            etype = (ntype, 'self', ntype)
            for i in range(count):
                edge_acc[etype][(i, i)] = 1.0

        # ---- CHANGE 10: per-relation min-max weight normalization ----
        for etype, d in edge_acc.items():
            if not d:
                continue
            vals = list(d.values())
            lo, hi = min(vals), max(vals)
            if hi - lo < 1e-12:
                continue
            for k in d:
                d[k] = (d[k] - lo) / (hi - lo)

        # =====================================================================
        # STEP 7: FINALIZE HETEROGRAPH
        # Every sample declares the FULL, FIXED set of canonical etypes
        # (v4 HOTFIX 1). F3: med relations added below.
        # =====================================================================
        ALL_CANONICAL_ETYPES = [
            ('diag', 'pmi_co_occurs', 'diag'),
            ('diag', 'co_occurs_with', 'proc'), ('proc', 'co_occurs_with', 'diag'),
            ('proc', 'pmi_co_occurs', 'proc'),
            ('proc', 'child_of', 'proc'), ('proc', 'parent_of', 'proc'),
            ('diag', 'child_of_category', 'diag_cat'), ('diag_cat', 'category_of', 'diag'),
            ('diag', 'member_of', 'visit'), ('visit', 'contains_diag', 'diag'),
            ('proc', 'member_of', 'visit'), ('visit', 'contains_proc', 'proc'),
            ('visit', 'precedes', 'visit'), ('visit', 'follows', 'visit'),
            ('diag', 'recurs_chain_to_visit', 'visit'), ('visit', 'recurs_chain_from_diag', 'diag'),
            ('diag', 'recurs_since_first_to_visit', 'visit'), ('visit', 'recurs_since_first_from_diag', 'diag'),
            ('proc', 'recurs_chain_to_visit', 'visit'), ('visit', 'recurs_chain_from_proc', 'proc'),
            ('proc', 'recurs_since_first_to_visit', 'visit'), ('visit', 'recurs_since_first_from_proc', 'proc'),
            ('hospital', 'owns', 'visit'), ('visit', 'owned_by', 'hospital'),
            ('hospital', 'broadcasts_to', 'diag'), ('diag', 'broadcast_from', 'hospital'),
            ('hospital', 'broadcasts_to', 'proc'), ('proc', 'broadcast_from', 'hospital'),
            ('diag', 'self', 'diag'), ('diag_cat', 'self', 'diag_cat'), ('proc', 'self', 'proc'),
            ('visit', 'self', 'visit'), ('hospital', 'self', 'hospital'),
            # ---- F3: medication relations (v5) ----
            ('med', 'member_of', 'visit'), ('visit', 'contains_med', 'med'),                       # C1
            ('med', 'recurs_chain_to_visit', 'visit'), ('visit', 'recurs_chain_from_med', 'med'),   # C2
            ('med', 'recurs_since_first_to_visit', 'visit'), ('visit', 'recurs_since_first_from_med', 'med'),  # C2
            ('diag', 'indicates', 'med'), ('med', 'indicated_by', 'diag'),                         # C3a
            ('proc', 'indicates', 'med'), ('med', 'indicated_by', 'proc'),                         # C5
            ('med', 'pmi_co_occurs', 'med'),                                                       # C4
            ('hospital', 'broadcasts_to', 'med'), ('med', 'broadcast_from', 'hospital'),           # C6
            ('med', 'self', 'med'),                                                                # C7
        ]   # MUST match the encoder's CANONICAL_ETYPES exactly (update the encoder!)

        graph_data = {}
        edge_weights = {}
        for etype in ALL_CANONICAL_ETYPES:
            d = edge_acc.get(etype, {})
            if d:
                pairs = list(d.keys())
                us = torch.tensor([p[0] for p in pairs], dtype=torch.long)
                vs = torch.tensor([p[1] for p in pairs], dtype=torch.long)
                ws = torch.tensor([d[p] for p in pairs], dtype=torch.float32)
            else:
                us = torch.zeros(0, dtype=torch.long)
                vs = torch.zeros(0, dtype=torch.long)
                ws = torch.zeros(0, dtype=torch.float32)
            graph_data[etype] = (us, vs)
            edge_weights[etype] = ws

        num_nodes_dict = {
            'diag': max(1, n_diag),
            'diag_cat': max(1, n_diagcat),
            'proc': max(1, n_proc),
            'med': max(1, n_med),            # F3
            'visit': max(1, n_visit),
            'hospital': 1,
        }

        g = dgl.heterograph(graph_data, num_nodes_dict=num_nodes_dict)
        for etype, w in edge_weights.items():
            g.edges[etype].data['w'] = w

        # ---- STEP 8: node feature tensors, per ntype ----
        def to_long(lst, fallback=0):
            return torch.LongTensor(lst) if lst else torch.LongTensor([fallback])

        def to_float(lst, fallback=1.0):
            return torch.FloatTensor(lst) if lst else torch.FloatTensor([fallback])

        def to_t2v(lst):
            return torch.FloatTensor(np.stack(lst)) if lst else torch.zeros(1, self.time2vec_dim)

        g.nodes['diag'].data['token_primary'] = to_long(diag_feats['token_primary'])
        g.nodes['diag'].data['token_secondary'] = (
            torch.LongTensor(diag_feats['token_secondary']) if diag_feats['token_secondary']
            else torch.LongTensor([PAD_SECONDARY])
        )
        g.nodes['diag'].data['freq'] = torch.log1p(to_float(diag_feats['freq'], 0.0))
        g.nodes['diag'].data['idf'] = to_float(diag_feats['idf'], 0.0)
        g.nodes['diag'].data['hosp_prev'] = to_float(diag_feats['hosp_prev'], 0.0)
        g.nodes['diag'].data['is_recurring'] = to_float(diag_feats['is_recurring'], 0.0)
        g.nodes['diag'].data['is_new'] = to_float(diag_feats['is_new'], 1.0)
        g.nodes['diag'].data['visit_count'] = to_float(diag_feats['visit_count'], 1.0)
        g.nodes['diag'].data['visits_since_first'] = to_float(diag_feats['visits_since_first'], 0.0)
        g.nodes['diag'].data['visits_since_last'] = to_float(diag_feats['visits_since_last'], 0.0)
        g.nodes['diag'].data['num_codes'] = to_float(diag_feats['num_codes'], 0.0)
        g.nodes['diag'].data['importance'] = to_float(diag_feats['importance'], 1.0)
        g.nodes['diag'].data['t2v'] = to_t2v(diag_feats['t2v'])
        g.nodes['diag'].data['is_pad'] = to_float(diag_feats['is_pad'], 1.0)      # I1

        g.nodes['diag_cat'].data['token_primary'] = to_long(diagcat_feats['token_primary'])
        g.nodes['diag_cat'].data['freq'] = torch.log1p(to_float(diagcat_feats['freq'], 0.0))
        g.nodes['diag_cat'].data['importance'] = to_float(diagcat_feats['importance'], 1.0)

        g.nodes['proc'].data['token_primary'] = to_long(proc_feats['token_primary'])
        g.nodes['proc'].data['freq'] = torch.log1p(to_float(proc_feats['freq'], 0.0))
        g.nodes['proc'].data['idf'] = to_float(proc_feats['idf'], 0.0)
        g.nodes['proc'].data['hosp_prev'] = to_float(proc_feats['hosp_prev'], 0.0)
        g.nodes['proc'].data['is_recurring'] = to_float(proc_feats['is_recurring'], 0.0)
        g.nodes['proc'].data['is_new'] = to_float(proc_feats['is_new'], 1.0)
        g.nodes['proc'].data['visit_count'] = to_float(proc_feats['visit_count'], 1.0)
        g.nodes['proc'].data['visits_since_first'] = to_float(proc_feats['visits_since_first'], 0.0)
        g.nodes['proc'].data['visits_since_last'] = to_float(proc_feats['visits_since_last'], 0.0)
        g.nodes['proc'].data['level_index'] = to_float(proc_feats['level_index'], 0.0)
        g.nodes['proc'].data['is_leaf'] = to_float(proc_feats['is_leaf'], 0.0)
        g.nodes['proc'].data['is_root'] = to_float(proc_feats['is_root'], 0.0)
        g.nodes['proc'].data['importance'] = to_float(proc_feats['importance'], 1.0)
        g.nodes['proc'].data['t2v'] = to_t2v(proc_feats['t2v'])
        g.nodes['proc'].data['is_pad'] = to_float(proc_feats['is_pad'], 1.0)      # I1

        # ---- 'med' node features (A1 / B1-B6) ----
        # token_primary = med_id + 1  (0 = padding)  =>  encoder embedding
        # needs MED_SIZE + 1 rows.
        g.nodes['med'].data['token_primary'] = to_long(med_feats['token_primary'])
        g.nodes['med'].data['freq'] = torch.log1p(to_float(med_feats['freq'], 0.0))
        g.nodes['med'].data['idf'] = to_float(med_feats['idf'], 0.0)
        g.nodes['med'].data['hosp_prev'] = to_float(med_feats['hosp_prev'], 0.0)
        g.nodes['med'].data['is_recurring'] = to_float(med_feats['is_recurring'], 0.0)
        g.nodes['med'].data['visit_count'] = to_float(med_feats['visit_count'], 0.0)
        g.nodes['med'].data['visits_since_first'] = to_float(med_feats['visits_since_first'], 0.0)
        g.nodes['med'].data['visits_since_last'] = to_float(med_feats['visits_since_last'], 0.0)
        g.nodes['med'].data['in_last_visit'] = to_float(med_feats['in_last_visit'], 0.0)
        g.nodes['med'].data['importance'] = to_float(med_feats['importance'], 1.0)
        g.nodes['med'].data['t2v'] = to_t2v(med_feats['t2v'])
        g.nodes['med'].data['is_pad'] = to_float(med_feats['is_pad'], 1.0)        # I1

        g.nodes['visit'].data['token_primary'] = to_long(visit_feats['token_primary'])
        g.nodes['visit'].data['freq'] = to_float(visit_feats['freq'], 1.0)
        g.nodes['visit'].data['is_new'] = to_float(visit_feats['is_new'], 1.0)
        g.nodes['visit'].data['visit_count'] = to_float(visit_feats['visit_count'], 1.0)
        g.nodes['visit'].data['visits_since_first'] = to_float(visit_feats['visits_since_first'], 0.0)
        g.nodes['visit'].data['visits_since_last'] = to_float(visit_feats['visits_since_last'], 0.0)
        g.nodes['visit'].data['level_index'] = to_float(visit_feats['level_index'], 0.0)
        g.nodes['visit'].data['importance'] = to_float(visit_feats['importance'], 1.0)
        g.nodes['visit'].data['t2v'] = to_t2v(visit_feats['t2v'])
        g.nodes['visit'].data['num_meds'] = to_float(visit_feats['num_meds'], 0.0)                 # D1
        g.nodes['visit'].data['med_overlap_prev'] = to_float(visit_feats['med_overlap_prev'], 0.0)  # D2
        g.nodes['visit'].data['is_pad'] = to_float(visit_feats['is_pad'], 1.0)    # I1

        g.nodes['hospital'].data['token_primary'] = to_long(hosp_feats['token_primary'])
        g.nodes['hospital'].data['freq'] = to_float(hosp_feats['freq'], 0.0)
        g.nodes['hospital'].data['idf'] = to_float(hosp_feats['idf'], 0.0)
        g.nodes['hospital'].data['hosp_prev'] = to_float(hosp_feats['hosp_prev'], 0.0)
        g.nodes['hospital'].data['is_recurring'] = to_float(hosp_feats['is_recurring'], 0.0)
        g.nodes['hospital'].data['is_new'] = to_float(hosp_feats['is_new'], 0.0)
        g.nodes['hospital'].data['visit_count'] = to_float(hosp_feats['visit_count'], 0.0)
        g.nodes['hospital'].data['visits_since_first'] = to_float(hosp_feats['visits_since_first'], 0.0)
        g.nodes['hospital'].data['visits_since_last'] = to_float(hosp_feats['visits_since_last'], 0.0)
        g.nodes['hospital'].data['importance'] = to_float(hosp_feats['importance'], 3.0)
        g.nodes['hospital'].data['t2v'] = to_t2v(hosp_feats['t2v'])

        # ---- STEP 9: label ----
        label = torch.zeros(self.MED_SIZE, dtype=torch.float32)
        for m in med_ids:
            if 0 <= m < self.MED_SIZE:
                label[m] = 1.0

        # ---- E1: previous-visit medication multi-hot (PAST visit only) ----
        prev_med = torch.zeros(self.MED_SIZE, dtype=torch.float32)
        if past_visit_data:
            for m in past_visit_data[-1]['med_ids']:
                if 0 <= m < self.MED_SIZE:
                    prev_med[m] = 1.0

        return g, label, prev_med, self.hospital_id, idx


# =============================================================================
# COLLATE FUNCTION  (E1: now also stacks prev_med)
# =============================================================================

def collate_batch(batch):
    graphs, labels, prev_meds, hids, indices = zip(*batch)
    batched_graph = dgl.batch(graphs)
    labels = torch.stack(labels, dim=0)
    prev_meds = torch.stack(prev_meds, dim=0)
    return batched_graph, labels, prev_meds, list(hids), list(indices)


# =============================================================================
# USAGE EXAMPLE
# =============================================================================
"""
vocab, max_codes_per_diag = build_diag_proc_vocab(train_df, vocab={})
# vocab['med'] must already exist: {raw_drug_token: label_index in 0..MED_SIZE-1}

global_pmi_diag     = build_global_pmi(train_df, vocab, node_type='diag')
global_pmi_proc     = build_global_pmi(train_df, vocab, node_type='proc')
hospital_pmi_diag   = build_hospital_pmi(train_df, vocab, node_type='diag')
hospital_pmi_proc   = build_hospital_pmi(train_df, vocab, node_type='proc')
global_idf          = build_global_idf(train_df, vocab, med_size=MED_SIZE)          # S1
hospital_stats      = build_hospital_stats(train_df, vocab, med_size=MED_SIZE)      # S2
patient_history     = build_patient_history(train_df)
ontology_cond_probs = build_ontology_conditional_probs(train_df, vocab)
med_cooc            = build_med_cooccurrence(train_df, vocab, med_size=MED_SIZE)    # S3

train_dataset = PatientGraphDataset(
    dataframe            = train_df,
    vocab                = vocab,
    med_size             = MED_SIZE,
    hospital_id          = hospital_id,
    global_pmi_diag      = global_pmi_diag,
    global_pmi_proc      = global_pmi_proc,
    hospital_pmi_diag    = hospital_pmi_diag,
    hospital_pmi_proc    = hospital_pmi_proc,
    global_idf           = global_idf,
    hospital_stats       = hospital_stats,
    patient_history      = patient_history,
    ontology_cond_probs  = ontology_cond_probs,
    med_cooc             = med_cooc,
    max_codes_per_diag   = max_codes_per_diag,
    decay_lambda         = 0.3,
    pmi_blend_alpha      = 0.5,
    time2vec_dim         = 8,
    loo_stats            = True,     # TRAIN dataset only (stats built from train_df)
)
# val / test datasets: same arguments but dataframe=val_df/test_df,
# patient_history covering those visits, and loo_stats=False.

from torch.utils.data import DataLoader
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, collate_fn=collate_batch)

# for g, labels, prev_meds, hids, idxs in train_loader: ...
"""

# New Longitudinal based Patient Graph Construction (v5 + I1 is_pad)
####################################################
####################################################
####################################################


##############################################
##############################################
##############################################
# New Longitudinal based Patient Graph Encoder — v6.1 (heterogeneous + MEDICATION nodes
#                                                      + per-node embedding output for decoder v7)
# (InfoMax contrastive loss REMOVED)

"""
=============================================================================
HMTE — Heterogeneous Multi-relational Temporal Encoder  (v6 = v5 + medication)
=============================================================================

-----------------------------------------------------------------------------
NEW IN v6 — MEDICATION INFORMATION (approved: EN-R1..R4, A1, A2, B1, C, D)
Matches patient_graph_construction_v5.py (6 node types, 47 canonical etypes).
-----------------------------------------------------------------------------
EN-R1  'med' added to NODE_TYPES; the 14 med etypes added to CANONICAL_ETYPES
       (names/directions identical to the v5 dataset's ALL_CANONICAL_ETYPES).
       NOTE: a relation missing from CANONICAL_ETYPES is silently skipped by
       Layer 1, so this list MUST stay identical to the dataset's list.
EN-R2  NodeInitializer: new 'med' branch -- 9 scalar features, med_embed with
       MED_SIZE + 1 rows (row = med_id + 1, row 0 = padding / dummy node),
       Time2Vec projection, type embedding. New constructor arg
       `med_vocab_size` (= MED_SIZE + 1).
EN-R3  'visit' scalar schema gains `num_meds` and `med_overlap_prev`
       (visit scalar MLP input 7 -> 9).
EN-R4  Constructor / usage example / docstrings updated; the DataLoader now
       yields the 5-tuple (g, labels, prev_meds, hids, indices).
A1     Readout stream: attention pooling over all REAL past med nodes.
A2     Readout stream: attention pooling over the meds given in the last
       past visit (in_last_visit > 0.5).
B1     For the two med streams an EMPTY selection returns a ZERO vector
       (instead of falling back to pooling every node, which would pool the
       inert dummy med node and look like real evidence). A1's mask also
       excludes the dummy node (token_primary > 0). The existing diag / proc
       / visit streams keep their previous behavior unchanged.
C      forward(..., return_med_nodes=True) additionally returns a dict with
       the final med-node embeddings and ids for a decoder copy mechanism.
       Default (False) returns just h_patient.
D      The med embedding is exposed (`encoder.med_embed`) and two helpers are
       provided: `get_med_embedding_weight()` -> [MED_SIZE, d_model] (row i =
       med id i) and `tie_med_embedding(weight)` for weight tying with the
       decoder/output head. Nothing is tied until the decoder section calls it.

-----------------------------------------------------------------------------
NEW IN v6.1 — PER-NODE EMBEDDINGS FOR THE v7 DECODER
-----------------------------------------------------------------------------
The v7 decoder lets every drug token cross-attend over the patient's
diag / proc / visit nodes (instead of one pooled patient vector), so the
encoder must hand over its FINAL per-node embeddings.

forward(g, return_med_nodes=False, return_node_embeddings=False)
  * return_node_embeddings=True also returns `node_out`, a dict
      {ntype: [g.num_nodes(ntype), d_model]}   for all 6 node types,
    row-aligned with g.nodes[ntype]. These are the same tensors the readout
    pools (after Layers 1-4), with gradients attached (the decoder's loss
    trains the encoder through them). The decoder uses the keys listed in
    its `cross_node_types` (default diag, proc, visit) and ignores the rest.
  * Return order is progressive, so every v6 call form is unchanged:
        encoder(g)                                       -> h_patient
        encoder(g, return_med_nodes=True)                -> (h_patient, med_out)
        encoder(g, return_node_embeddings=True)          -> (h_patient, node_out)
        encoder(g, return_med_nodes=True,
                   return_node_embeddings=True)          -> (h_patient, med_out, node_out)
  * Nothing else in the encoder changed. The dataset's new `is_pad` node
    feature (patient_graph_construction_v5.py, I1) is intentionally NOT read
    here: Layer 0 only reads the keys in NodeInitializer.SCALAR_KEYS, so the
    extra key is simply ignored. The decoder is what masks `is_pad` nodes.

-----------------------------------------------------------------------------
CHANGE (InfoMax removal)
-----------------------------------------------------------------------------
The Graph InfoMax contrastive regularizer is removed entirely: Layer 5
(compute_multi_type_graph_summary, GraphInfoMaxLoss), the constructor args
infomax_temperature / infomax_weight, the `hospital_ids` and `training`
arguments of forward() (they were used only by InfoMax), and the
`infomax_loss` return value. forward() now returns `h_patient` alone
(or `(h_patient, med_out)` when return_med_nodes=True). Layer numbering is
kept as-is (Layer 5 simply no longer exists) so other references still match.

=============================================================================
(v5 notes below are retained)
=============================================================================

THIS FILE replaces the v4 (Change E/F) encoder to match the v4 DATASET
(patient_graph_v4.py), which moved from a homogeneous dgl.graph +
g.edata['etype'] to a real dgl.heterograph with 5 node types and ~24
canonical (src_ntype, relation, dst_ntype) edge types. That dataset change
invalidates almost every assumption the old encoder made about its input,
so this is a ground-up rewrite of Layers 0, 1, 4, 5, 6. Layers 2 and 3 keep
their prior fixes (bidirectional Tree-LSTM ontology propagation, uncapped
sinusoidal temporal encoding) but are adapted to the new node/feature
layout. Nothing here reintroduces a homogeneous "flatten everything and
tag with etype" representation -- every layer operates on a per-node-type
dict of features, which is the correct way to consume a dgl.heterograph.

WHAT CHANGED AND WHY (mapped to what the v4 dataset now provides):

CHANGE G — Full heterogeneous rewrite of node init + message passing.
  The old NodeInitializer/RelationAttentionLayer assumed one global node
  index space and a scalar etype id per edge. The v4 dataset has none of
  that: node features live on g.nodes[ntype].data[...] per type, and
  edges live on g.edges[canonical_etype].data['w'] per relation. Layer 0
  now reads directly from `g` (no more externally-threaded flat feature
  tensors), and Layer 1 is a proper per-relation attention layer that
  iterates g.canonical_etypes, operates on each relation's subgraph via
  DGL's `g[etype]` view, and uses `dgl.nn.functional.edge_softmax` for
  correct per-destination-node attention normalization within that
  relation -- not a manual scatter_add softmax over an etype-masked
  homogeneous edge list.

CHANGE H — Per-node-type scalar feature MLPs (no more shared 13-dim MLP).
  The old model forced every node type through one shared 13-scalar
  projection, padding types that don't have a given feature with zeros
  (e.g. 'is_leaf' means nothing for a diag node, 'num_codes' means
  nothing for a visit node). The heterograph dataset now genuinely gives
  each node type its own feature schema (diag: 10 scalars, diag_cat: 2,
  proc: 12, visit: 7, hospital: 9), so Layer 0 uses one right-sized MLP
  per node type instead of one oversized, mostly-padded shared MLP.

CHANGE I — New DiagHierarchyPropagation sub-layer (uses the dataset's new
'diag_cat' ontology, mirrors the existing proc ontology propagation), AND
both ontology propagations now use WEIGHTED aggregation.
  The dataset now builds a diagnosis category ontology (diag group ->
  ICD9-category node, via child_of_category / category_of edges) that
  the old encoder had no way to consume (it didn't exist yet). Layer 2
  now runs TWO bidirectional Tree-LSTM propagations: the existing one
  over the proc ontology (proc<->proc), and a new one over the diag
  ontology (diag<->diag_cat), so rare/novel diagnosis codes can borrow
  representation strength from their parent category exactly the way
  procedures already borrowed it from their ancestor path.
  Both propagations aggregate neighbors via `_weighted_mean_aggregate`,
  weighted by the dataset's Change-5a ontology edge weight (P(child |
  parent) conditional probability) -- NOT a plain unweighted mean. An
  earlier draft of this file used unweighted `fn.mean` here, which
  silently dropped that signal at exactly the layer meant to reason
  over the hierarchy (Layer 1's attention already saw the weight;
  Layer 2 didn't). Fixed so a child that's the dominant realization of
  its parent actually contributes more to that parent's representation
  than a rare sibling does.

CHANGE J — Layer 0 now consumes the dataset's Time2Vec node feature.
  Diag/proc/visit nodes carry a precomputed `t2v` feature (fixed-
  frequency sinusoidal encoding of a recency scalar). A shared learnable
  `time_proj: Linear(time2vec_dim, d_model)` folds this into each node's
  initial representation alongside its token and scalar embeddings.
  ('diag_cat' and, functionally, 'hospital' carry no meaningful t2v --
  diag_cat gets none from the dataset at all, so it's a fixed zero
  vector; hospital's t2v is stored as zeros by the dataset already, so
  projecting it just contributes the projection's bias.)

CHANGE K — Attention modulated by the dataset's per-relation normalized
edge weight, combined ADDITIVELY IN LOG-SPACE before edge_softmax.
  The dataset already computes -- and min-max normalizes PER RELATION --
  a real weight for every edge (blended NPMI, ontology conditional
  probability, hospital-visit typicality, recency-decayed broadcast,
  etc.). That weight is folded into each edge's raw attention logit as
  `logits + log(w)` before the per-relation edge_softmax -- NOT
  `logits * w`. Multiplying the logit only shrinks it toward zero and
  does not reliably suppress a low-weight edge's share of softmax
  attention; adding log(w) is the form that actually makes w act as a
  genuine multiplicative prior on the post-softmax attention
  probability (exp(a + log w) = exp(a) * w), so an edge the dataset
  normalized to w~0 -- the weakest edge of its relation -- is actually
  suppressed toward ~0 attention mass, matching what that weight is
  supposed to mean.

CHANGE L — Hospital cross-attention simplified via repeat_interleave.
  The dataset guarantees exactly ONE 'hospital' node per graph
  (num_nodes_dict['hospital'] = 1), so h_dict['hospital'] is already
  exactly [batch_size, d_model] with no need to mean-pool or manually
  loop over per-graph offsets to find "the" hospital node the way v3/v4
  had to search for hospital nodes inside a homogeneous mixed-type node
  list. Attention keys/values are computed once and repeat_interleave'd
  out to each node type's per-graph node count.

CHANGE M — forward() signature radically simplified.
  Because every node feature now lives on `g` itself and `dgl.batch`
  batches heterograph node/edge data automatically, `HMTEEncoder.forward`
  takes just (g) instead of the ~17 separate flat tensors v3/v4 needed.
  This directly mirrors the dataset's `collate_batch`, which now returns
  (batched_graph, labels, prev_meds, hids, indices).

CHANGE N — Relation aggregation is now a per-destination-node AVERAGE,
not a raw sum.
  Layer 1 previously summed messages from every relation landing on a
  node type before a single shared out_proj + LayerNorm. Node types with
  many incoming relations (visit: up to 10) would produce larger
  pre-norm magnitude than types with few (diag_cat: 1) purely from
  relation COUNT, not informativeness. LayerNorm absorbs this
  numerically, but it still means a node's total incoming signal scales
  with how many relations happen to touch it rather than being on equal
  footing. Fixed by dividing each node's summed messages by the true
  per-node count of relations that delivered it at least one message
  (via each relation subgraph's `in_degrees()` -- NOT a single
  batch-wide "is this relation non-empty anywhere" constant, since
  individual nodes within the same batched graph legitimately receive
  from different numbers of relations, e.g. a diag node with no
  same-visit co-diagnosis has no Type-0 PMI edge at all while another
  diag node in the same batch might).

`max_visits` and `NUM_EDGE_TYPES` are gone entirely -- they were already
unused/irrelevant after v4's Change E/F, and a heterograph has no single
"edge type count" scalar to speak of (relations are a dict key, not an
integer id).

IMPORTANT — this file was written and syntax-checked in an environment
where a working `dgl` runtime matching the installed `torch` build could
not be obtained (no compiled graphbolt backend available for that torch
version, and DGL's own release channel isn't network-reachable here), so
it has NOT been execution-tested against a real heterograph. The DGL APIs
used below (`g[canonical_etype]` relation-subgraph slicing,
`dgl.nn.functional.edge_softmax`, `fn.u_add_v` / `fn.u_mul_e` /
`fn.copy_u` message functions, `g.batch_num_nodes(ntype)`) are all
standard, stable, documented DGL heterograph APIs, but please run one
batch through this on your machine before trusting it for training and
let me know if any call signature doesn't match your installed DGL
version -- most likely culprit if something breaks is a DGL-version
difference in `edge_softmax`'s expected input shape or in relation-subgraph
node id re-indexing.

=============================================================================
NODE TYPES (6, 'med' is new in v6)
=============================================================================
  'diag', 'diag_cat', 'proc', 'med', 'visit', 'hospital'

CANONICAL EDGE TYPES  (must match patient_graph_construction_v5.py exactly)
=============================================================================
  --- v6 medication relations (14) ---
  ('med','member_of','visit'), ('visit','contains_med','med')
  ('med','recurs_chain_to_visit','visit'), ('visit','recurs_chain_from_med','med')
  ('med','recurs_since_first_to_visit','visit'), ('visit','recurs_since_first_from_med','med')
  ('diag','indicates','med'), ('med','indicated_by','diag')
  ('proc','indicates','med'), ('med','indicated_by','proc')
  ('med','pmi_co_occurs','med')
  ('hospital','broadcasts_to','med'), ('med','broadcast_from','hospital')
  ('med','self','med')
  --- v5 relations ---
  ('diag','pmi_co_occurs','diag')
  ('diag','co_occurs_with','proc'), ('proc','co_occurs_with','diag')
  ('proc','pmi_co_occurs','proc')
  ('proc','child_of','proc'), ('proc','parent_of','proc')
  ('diag','child_of_category','diag_cat'), ('diag_cat','category_of','diag')
  ('diag','member_of','visit'), ('visit','contains_diag','diag')
  ('proc','member_of','visit'), ('visit','contains_proc','proc')
  ('visit','precedes','visit'), ('visit','follows','visit')
  ('diag','recurs_chain_to_visit','visit'), ('visit','recurs_chain_from_diag','diag')
  ('diag','recurs_since_first_to_visit','visit'), ('visit','recurs_since_first_from_diag','diag')
  ('proc','recurs_chain_to_visit','visit'), ('visit','recurs_chain_from_proc','proc')
  ('proc','recurs_since_first_to_visit','visit'), ('visit','recurs_since_first_from_proc','proc')
  ('hospital','owns','visit'), ('visit','owned_by','hospital')
  ('hospital','broadcasts_to','diag'), ('diag','broadcast_from','hospital')
  ('hospital','broadcasts_to','proc'), ('proc','broadcast_from','hospital')
  ('diag','self','diag'), ('diag_cat','self','diag_cat'), ('proc','self','proc'),
  ('visit','self','visit'), ('hospital','self','hospital')
=============================================================================
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl.function as fn
from dgl.nn.functional import edge_softmax


# =============================================================================
# CONSTANTS  (must match patient_graph_v4.py)
# =============================================================================

NODE_TYPES = ['diag', 'diag_cat', 'proc', 'med', 'visit', 'hospital']   # EN-R1: + 'med'
NTYPE2ID = {nt: i for i, nt in enumerate(NODE_TYPES)}
NUM_NODE_TYPES = len(NODE_TYPES)

# v6.1: node types whose final embeddings are returned by forward(return_node_embeddings=True)
NODE_OUT_TYPES = tuple(NODE_TYPES)

CANONICAL_ETYPES = [
    ('diag', 'pmi_co_occurs', 'diag'),
    ('diag', 'co_occurs_with', 'proc'), ('proc', 'co_occurs_with', 'diag'),
    ('proc', 'pmi_co_occurs', 'proc'),
    ('proc', 'child_of', 'proc'), ('proc', 'parent_of', 'proc'),
    ('diag', 'child_of_category', 'diag_cat'), ('diag_cat', 'category_of', 'diag'),
    ('diag', 'member_of', 'visit'), ('visit', 'contains_diag', 'diag'),
    ('proc', 'member_of', 'visit'), ('visit', 'contains_proc', 'proc'),
    ('visit', 'precedes', 'visit'), ('visit', 'follows', 'visit'),
    ('diag', 'recurs_chain_to_visit', 'visit'), ('visit', 'recurs_chain_from_diag', 'diag'),
    ('diag', 'recurs_since_first_to_visit', 'visit'), ('visit', 'recurs_since_first_from_diag', 'diag'),
    ('proc', 'recurs_chain_to_visit', 'visit'), ('visit', 'recurs_chain_from_proc', 'proc'),
    ('proc', 'recurs_since_first_to_visit', 'visit'), ('visit', 'recurs_since_first_from_proc', 'proc'),
    ('hospital', 'owns', 'visit'), ('visit', 'owned_by', 'hospital'),
    ('hospital', 'broadcasts_to', 'diag'), ('diag', 'broadcast_from', 'hospital'),
    ('hospital', 'broadcasts_to', 'proc'), ('proc', 'broadcast_from', 'hospital'),
    ('diag', 'self', 'diag'), ('diag_cat', 'self', 'diag_cat'), ('proc', 'self', 'proc'),
    ('visit', 'self', 'visit'), ('hospital', 'self', 'hospital'),
    # ---- EN-R1: medication relations (14) -- identical to the v5 dataset ----
    ('med', 'member_of', 'visit'), ('visit', 'contains_med', 'med'),
    ('med', 'recurs_chain_to_visit', 'visit'), ('visit', 'recurs_chain_from_med', 'med'),
    ('med', 'recurs_since_first_to_visit', 'visit'), ('visit', 'recurs_since_first_from_med', 'med'),
    ('diag', 'indicates', 'med'), ('med', 'indicated_by', 'diag'),
    ('proc', 'indicates', 'med'), ('med', 'indicated_by', 'proc'),
    ('med', 'pmi_co_occurs', 'med'),
    ('hospital', 'broadcasts_to', 'med'), ('med', 'broadcast_from', 'hospital'),
    ('med', 'self', 'med'),
]


def _etype_key(etype):
    """Canonical etype tuple -> a valid ModuleDict/ParameterDict string key."""
    return '__'.join(etype)


# =============================================================================
# Parameter-free sinusoidal encoding (unchanged from v4's Change E)
# =============================================================================

def _weighted_mean_aggregate(sub_g, h_src, weight_key='w'):
    """
    Weighted mean of `h_src` over `sub_g`'s edges, weighted by
    `sub_g.edata[weight_key]`, per destination node.

    AUDIT FIX: ProcHierarchyPropagation / DiagHierarchyPropagation
    previously used plain `fn.copy_u` + `fn.mean`, i.e. UNWEIGHTED
    averaging over ontology neighbors. That silently ignored the
    dataset's Change-5a ontology weight (P(child | parent) conditional
    probability) at exactly the layer meant to reason over the
    hierarchy -- Layer 1's attention saw that weight, Layer 2 didn't.
    This replaces the unweighted aggregation everywhere ontology
    propagation happens.
    """
    with sub_g.local_scope():
        d_model = h_src.size(-1)
        sub_g.srcdata['_h'] = h_src
        w = sub_g.edata[weight_key]
        sub_g.edata['_w_exp'] = w.unsqueeze(-1).expand(-1, d_model)
        sub_g.update_all(fn.u_mul_e('_h', '_w_exp', '_m'), fn.sum('_m', '_wsum_h'))
        sub_g.update_all(fn.copy_e(weight_key, '_we'), fn.sum('_we', '_wsum'))
        agg = sub_g.dstdata['_wsum_h']
        wsum = sub_g.dstdata['_wsum'].clamp(min=1e-6).unsqueeze(-1)
        return agg / wsum


def sinusoidal_position_encoding(values, d_model, device):
    """
    values  : FloatTensor [V]  raw, uncapped position/gap values
    Returns : FloatTensor [V, d_model]
    """
    values = values.float().unsqueeze(-1)
    i = torch.arange(d_model, device=device).float().unsqueeze(0)
    angle_rates = 1.0 / torch.pow(10000.0, (2.0 * (i // 2)) / d_model)
    angles = values * angle_rates
    pe = torch.zeros_like(angles)
    pe[:, 0::2] = torch.sin(angles[:, 0::2])
    pe[:, 1::2] = torch.cos(angles[:, 1::2])
    return pe


# =============================================================================
# LAYER 0 — NODE INITIALIZATION  (CHANGE G, H, J)
# =============================================================================

class MultiCodeFusion(nn.Module):
    """
    Unchanged in spirit from v4: fuses a DIAG node's representative code
    embedding with a masked-mean pool over its (zero-padded) secondary
    codes, so groups with more/fewer codes aren't diluted or penalized.
    """

    def __init__(self, d_model, diag_code_vocab_size):
        super().__init__()
        self.diag_code_embed = nn.Embedding(diag_code_vocab_size, d_model, padding_idx=0)
        self.fusion_proj = nn.Linear(d_model * 2, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, primary_ids, secondary_ids):
        e_primary = self.diag_code_embed(primary_ids)                 # [N, d]
        e_sec_all = self.diag_code_embed(secondary_ids)                # [N, max_codes, d]
        sec_mask = (secondary_ids != 0).float().unsqueeze(-1)          # [N, max_codes, 1]
        sec_sum = (e_sec_all * sec_mask).sum(dim=1)
        sec_count = sec_mask.sum(dim=1).clamp(min=1.0)
        e_secondary = sec_sum / sec_count

        fused = (e_primary + e_secondary
                 + self.fusion_proj(torch.cat([e_primary, e_secondary], dim=-1)))
        return self.norm(fused)


class NodeInitializer(nn.Module):
    """
    Layer 0: converts every node type's own feature schema into a shared
    d_model space, reading directly from `g.nodes[ntype].data[...]`.

    CHANGE H: one right-sized scalar MLP per node type instead of one
    shared, mostly-padded 13-dim MLP.
    CHANGE J: folds in the dataset's Time2Vec `t2v` feature via a shared
    learnable projection (zero for 'diag_cat', which has no t2v field).

    Returns a dict {ntype: [N_ntype, d_model]}.
    """

    # (ntype -> ordered list of scalar feature keys actually present in
    # the v4 dataset for that node type)
    SCALAR_KEYS = {
        'diag': ['freq', 'idf', 'hosp_prev', 'is_recurring', 'is_new',
                 'visit_count', 'visits_since_first', 'visits_since_last',
                 'num_codes', 'importance'],
        'diag_cat': ['freq', 'importance'],
        'proc': ['freq', 'idf', 'hosp_prev', 'is_recurring', 'is_new',
                 'visit_count', 'visits_since_first', 'visits_since_last',
                 'level_index', 'is_leaf', 'is_root', 'importance'],
        'visit': ['freq', 'is_new', 'visit_count', 'visits_since_first',
                  'visits_since_last', 'level_index', 'importance',
                  'num_meds', 'med_overlap_prev'],                      # EN-R3 (D1, D2)
        # EN-R2: medication node schema (B1-B6 of the v5 dataset)
        'med': ['freq', 'idf', 'hosp_prev', 'is_recurring', 'visit_count',
                'visits_since_first', 'visits_since_last', 'in_last_visit',
                'importance'],
        'hospital': ['freq', 'idf', 'hosp_prev', 'is_recurring', 'is_new',
                     'visit_count', 'visits_since_first', 'visits_since_last',
                     'importance'],
    }

    def __init__(
        self,
        d_model,
        diag_code_vocab_size,
        diag_cat_vocab_size,
        proc_vocab_size,
        hosp_vocab_size,
        med_vocab_size,          # EN-R2: MED_SIZE + 1 (row = med_id + 1, row 0 = padding)
        time2vec_dim=8,
        dropout=0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.time2vec_dim = time2vec_dim

        self.diag_fusion = MultiCodeFusion(d_model, diag_code_vocab_size)
        self.diag_cat_embed = nn.Embedding(diag_cat_vocab_size, d_model, padding_idx=0)
        self.proc_embed = nn.Embedding(proc_vocab_size, d_model, padding_idx=0)
        self.hosp_embed = nn.Embedding(hosp_vocab_size, d_model, padding_idx=0)
        self.med_embed = nn.Embedding(med_vocab_size, d_model, padding_idx=0)   # EN-R2 / D
        # visit: intentionally no token embedding table -- CHANGE F from v4
        # carries forward unchanged. token_primary is hardcoded to 0 for
        # every visit node by the dataset, so a lookup table indexed by it
        # can structurally never learn anything; visit identity comes from
        # its scalar_mlp, type_embed, t2v, and Layer 3's temporal encoding.

        self.scalar_mlp = nn.ModuleDict({
            nt: nn.Sequential(
                nn.Linear(len(keys), d_model * 2 if len(keys) > 2 else d_model),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(d_model * 2 if len(keys) > 2 else d_model, d_model),
            )
            for nt, keys in self.SCALAR_KEYS.items()
        })

        self.time_proj = nn.Linear(time2vec_dim, d_model)   # shared across types with t2v

        self.type_embed = nn.Embedding(NUM_NODE_TYPES, d_model)

        self.out_proj = nn.ModuleDict({nt: nn.Linear(d_model * 4, d_model) for nt in NODE_TYPES})
        self.norm = nn.ModuleDict({nt: nn.LayerNorm(d_model) for nt in NODE_TYPES})
        self.dropout = nn.Dropout(dropout)

    def _scalars(self, ntype, ndata):
        return torch.stack([ndata[k] for k in self.SCALAR_KEYS[ntype]], dim=-1)

    def _type_ids(self, ntype, n, device):
        return torch.full((n,), NTYPE2ID[ntype], dtype=torch.long, device=device)

    def forward(self, g):
        device = g.device
        h_dict = {}

        # ---- DIAG ----
        nd = g.nodes['diag'].data
        n_diag = nd['token_primary'].size(0)
        token_emb = self.diag_fusion(nd['token_primary'], nd['token_secondary'])
        scalar_emb = self.scalar_mlp['diag'](self._scalars('diag', nd))
        t2v_emb = self.time_proj(nd['t2v'])
        type_emb = self.type_embed(self._type_ids('diag', n_diag, device))
        h = self.out_proj['diag'](torch.cat([token_emb, scalar_emb, t2v_emb, type_emb], dim=-1))
        h_dict['diag'] = self.dropout(self.norm['diag'](h))

        # ---- DIAG_CAT (no t2v feature in the dataset -> zero vector) ----
        ndc = g.nodes['diag_cat'].data
        n_diagcat = ndc['token_primary'].size(0)
        safe_ids = ndc['token_primary'].clamp(0, self.diag_cat_embed.num_embeddings - 1)
        token_emb = self.diag_cat_embed(safe_ids)
        scalar_emb = self.scalar_mlp['diag_cat'](self._scalars('diag_cat', ndc))
        t2v_emb = torch.zeros(n_diagcat, self.d_model, device=device)
        type_emb = self.type_embed(self._type_ids('diag_cat', n_diagcat, device))
        h = self.out_proj['diag_cat'](torch.cat([token_emb, scalar_emb, t2v_emb, type_emb], dim=-1))
        h_dict['diag_cat'] = self.dropout(self.norm['diag_cat'](h))

        # ---- PROC ----
        npx = g.nodes['proc'].data
        n_proc = npx['token_primary'].size(0)
        safe_ids = npx['token_primary'].clamp(0, self.proc_embed.num_embeddings - 1)
        token_emb = self.proc_embed(safe_ids)
        scalar_emb = self.scalar_mlp['proc'](self._scalars('proc', npx))
        t2v_emb = self.time_proj(npx['t2v'])
        type_emb = self.type_embed(self._type_ids('proc', n_proc, device))
        h = self.out_proj['proc'](torch.cat([token_emb, scalar_emb, t2v_emb, type_emb], dim=-1))
        h_dict['proc'] = self.dropout(self.norm['proc'](h))

        # ---- MED (EN-R2) ----
        nm = g.nodes['med'].data
        n_med = nm['token_primary'].size(0)
        safe_ids = nm['token_primary'].clamp(0, self.med_embed.num_embeddings - 1)
        token_emb = self.med_embed(safe_ids)
        scalar_emb = self.scalar_mlp['med'](self._scalars('med', nm))
        t2v_emb = self.time_proj(nm['t2v'])
        type_emb = self.type_embed(self._type_ids('med', n_med, device))
        h = self.out_proj['med'](torch.cat([token_emb, scalar_emb, t2v_emb, type_emb], dim=-1))
        h_dict['med'] = self.dropout(self.norm['med'](h))

        # ---- VISIT (no learned token embedding -- CHANGE F carried over) ----
        nv = g.nodes['visit'].data
        n_visit = nv['token_primary'].size(0)
        token_emb = torch.zeros(n_visit, self.d_model, device=device)
        scalar_emb = self.scalar_mlp['visit'](self._scalars('visit', nv))
        t2v_emb = self.time_proj(nv['t2v'])
        type_emb = self.type_embed(self._type_ids('visit', n_visit, device))
        h = self.out_proj['visit'](torch.cat([token_emb, scalar_emb, t2v_emb, type_emb], dim=-1))
        h_dict['visit'] = self.dropout(self.norm['visit'](h))

        # ---- HOSPITAL ----
        nh = g.nodes['hospital'].data
        n_hosp = nh['token_primary'].size(0)
        safe_ids = nh['token_primary'].clamp(0, self.hosp_embed.num_embeddings - 1)
        token_emb = self.hosp_embed(safe_ids)
        scalar_emb = self.scalar_mlp['hospital'](self._scalars('hospital', nh))
        t2v_emb = self.time_proj(nh['t2v'])   # dataset stores zeros here; contributes bias only
        type_emb = self.type_embed(self._type_ids('hospital', n_hosp, device))
        h = self.out_proj['hospital'](torch.cat([token_emb, scalar_emb, t2v_emb, type_emb], dim=-1))
        h_dict['hospital'] = self.dropout(self.norm['hospital'](h))

        return h_dict   # {ntype: [N_ntype, d_model]}


# =============================================================================
# LAYER 1 — HETEROGENEOUS RELATION-AWARE ATTENTION  (CHANGE G, K)
# =============================================================================

class HeteroRelationAttentionLayer(nn.Module):
    """
    Single heterogeneous R-GAT layer over ALL canonical etypes in
    CANONICAL_ETYPES.

    For each relation r = (srctype, rel, dsttype) present in the batched
    graph:
      - separate source/dest/message projections (W_src, W_dst, W_msg)
      - separate per-head attention vectors (attn_src, attn_dst)
      - additive (GATv2-style) attention logit: a_src . W_src(h_src) +
        a_dst . W_dst(h_dst), summed per head
      - CHANGE K: log(w) of the dataset's precomputed, per-relation-
        normalized edge weight g.edges[r].data['w'] is ADDED to the logit
        BEFORE edge_softmax (a multiplicative prior on attention probability)
      - `dgl.nn.functional.edge_softmax` normalizes per destination node
        WITHIN that relation's subgraph (correct multi-relation softmax,
        not a manual scatter_add over the whole heterogeneous edge set)

    Per-destination-type aggregation: messages from every relation
    targeting a given node type are summed then AVERAGED (CHANGE N) by
    the true per-node count of relations that actually delivered a
    message to that node, then passed through a per-type residual + FFN
    block. Sum-then-average (not concat) is used because the number of
    relations landing on each node type differs (v6: diag: 9, proc: 9,
    med: 8, visit: 13, hospital: 5, diag_cat: 1) and even varies node-to-node
    within one node type -- concatenation would need a fixed per-type
    output dimension and doesn't generalize across that heterogeneity,
    and a raw sum without the per-node average would let a node's total
    signal magnitude scale with relation count rather than
    informativeness.
    """

    def __init__(self, d_model, canonical_etypes, ntypes, num_heads=4, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.ntypes = ntypes
        self.canonical_etypes = canonical_etypes

        self.W_src = nn.ModuleDict({_etype_key(et): nn.Linear(d_model, d_model, bias=False)
                                     for et in canonical_etypes})
        self.W_dst = nn.ModuleDict({_etype_key(et): nn.Linear(d_model, d_model, bias=False)
                                     for et in canonical_etypes})
        self.W_msg = nn.ModuleDict({_etype_key(et): nn.Linear(d_model, d_model, bias=False)
                                     for et in canonical_etypes})
        self.attn_src = nn.ParameterDict({_etype_key(et): nn.Parameter(torch.randn(1, num_heads, self.d_head) * 0.02)
                                           for et in canonical_etypes})
        self.attn_dst = nn.ParameterDict({_etype_key(et): nn.Parameter(torch.randn(1, num_heads, self.d_head) * 0.02)
                                           for et in canonical_etypes})

        self.out_proj = nn.ModuleDict({nt: nn.Linear(d_model, d_model) for nt in ntypes})
        self.norm1 = nn.ModuleDict({nt: nn.LayerNorm(d_model) for nt in ntypes})
        self.norm2 = nn.ModuleDict({nt: nn.LayerNorm(d_model) for nt in ntypes})
        self.ffn = nn.ModuleDict({
            nt: nn.Sequential(
                nn.Linear(d_model, d_model * 4),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model * 4, d_model),
            )
            for nt in ntypes
        })
        self.dropout = nn.Dropout(dropout)

    def forward(self, g, h_dict):
        device = next(iter(h_dict.values())).device
        agg = {nt: torch.zeros(h_dict[nt].size(0), self.d_model, device=device) for nt in self.ntypes}
        # CHANGE (relation-count normalization): per-DESTINATION-NODE count of
        # how many distinct relations actually delivered >=1 message to it.
        # A batch-wide "this relation type is non-empty somewhere" constant
        # would be too coarse -- individual nodes within the same batched
        # graph legitimately receive from different numbers of relations
        # (e.g. a diag node with no same-visit co-diagnosis has no Type-0 PMI
        # edge at all, while another diag node in the same batch might).
        # Dividing by the true per-node count keeps every relation's
        # contribution on comparable footing regardless of how many relations
        # (1 for diag_cat, up to 10 for visit) happen to target that node.
        rel_count = {nt: torch.zeros(h_dict[nt].size(0), 1, device=device) for nt in self.ntypes}

        for et in g.canonical_etypes:
            if et not in self.canonical_etypes:
                continue   # unseen relation not in our registry -- skip defensively
            if g.num_edges(et) == 0:
                continue
            srctype, _, dsttype = et
            key = _etype_key(et)

            sub_g = g[et]
            h_src = h_dict[srctype]
            h_dst = h_dict[dsttype]

            src_proj = self.W_src[key](h_src).view(-1, self.num_heads, self.d_head)
            dst_proj = self.W_dst[key](h_dst).view(-1, self.num_heads, self.d_head)
            msg_proj = self.W_msg[key](h_src).view(-1, self.num_heads, self.d_head)

            with sub_g.local_scope():
                sub_g.srcdata['_src_a'] = (src_proj * self.attn_src[key]).sum(-1)   # [Nsrc, heads]
                sub_g.dstdata['_dst_a'] = (dst_proj * self.attn_dst[key]).sum(-1)   # [Ndst, heads]
                sub_g.apply_edges(fn.u_add_v('_src_a', '_dst_a', '_e'))
                logits = F.leaky_relu(sub_g.edata['_e'], 0.2)                       # [E, heads]

                # CHANGE K (fixed): the dataset's per-relation-normalized weight
                # is folded in ADDITIVELY in log-space, not multiplicatively on
                # the raw logit. exp(a + log w) = exp(a) * w, so after
                # edge_softmax this makes w act as a genuine multiplicative
                # prior on attention PROBABILITY: an edge the dataset
                # normalized to w~0 (the weakest edge of its relation) is
                # actually suppressed toward ~0 attention mass. Multiplying
                # the pre-softmax logit by w instead (an earlier draft of this
                # layer did this) only shrinks the logit toward 0, which does
                # NOT reliably suppress that edge's softmax share -- exp(0) is
                # not small, so a "weakest edge" could still win a real slice
                # of attention purely because its competitors also got
                # shrunk. Log-space addition is the standard way frameworks
                # (relative position bias, Graphormer-style edge encodings,
                # etc.) inject a fixed prior into an attention softmax.
                ew = sub_g.edata['w'].unsqueeze(-1)                                 # [E, 1]
                logits = logits + torch.log(ew.clamp(min=1e-6))

                attn = edge_softmax(sub_g, logits)                                  # [E, heads]

                sub_g.srcdata['_msg'] = msg_proj
                # BUGFIX: attn is [E, heads] but msg_proj is [N, heads, d_head] --
                # fn.u_mul_e needs the edge feature's trailing dims to broadcast
                # against the node feature's trailing dims (heads, d_head), which
                # requires an explicit trailing singleton dim ([E, heads, 1]), not
                # [E, heads] as-is (that only accidentally "works" shape-wise if
                # num_heads happens to equal d_head, and raises a DGL broadcasting
                # error otherwise -- e.g. num_heads=2, d_head=150).
                sub_g.edata['_a'] = attn.unsqueeze(-1)
                sub_g.update_all(fn.u_mul_e('_msg', '_a', '_m'), fn.sum('_m', '_agg'))
                out = sub_g.dstdata['_agg'].reshape(-1, self.d_model)

                has_edge = (sub_g.in_degrees() > 0).float().unsqueeze(-1)           # [Ndst, 1]

            agg[dsttype] = agg[dsttype] + out
            rel_count[dsttype] = rel_count[dsttype] + has_edge

        for nt in self.ntypes:
            agg[nt] = agg[nt] / rel_count[nt].clamp(min=1.0)

        h_new = {}
        for nt in self.ntypes:
            fused = self.dropout(self.out_proj[nt](agg[nt]))
            h1 = self.norm1[nt](h_dict[nt] + fused)
            h2 = self.norm2[nt](h1 + self.dropout(self.ffn[nt](h1)))
            h_new[nt] = h2
        return h_new


class HeteroRelationalGAT(nn.Module):
    """Stacked heterogeneous R-GAT with a multi-layer skip connection per node type."""

    def __init__(self, d_model, canonical_etypes, ntypes, num_heads=4, num_layers=3, dropout=0.1):
        super().__init__()
        self.ntypes = ntypes
        self.layers = nn.ModuleList([
            HeteroRelationAttentionLayer(d_model, canonical_etypes, ntypes, num_heads, dropout)
            for _ in range(num_layers)
        ])
        self.skip_proj = nn.ModuleDict({nt: nn.Linear(d_model * num_layers, d_model) for nt in ntypes})
        self.norm = nn.ModuleDict({nt: nn.LayerNorm(d_model) for nt in ntypes})

    def forward(self, g, h_dict):
        layer_outs = {nt: [] for nt in self.ntypes}
        h = h_dict
        for layer in self.layers:
            h = layer(g, h)
            for nt in self.ntypes:
                layer_outs[nt].append(h[nt])

        h_out = {}
        for nt in self.ntypes:
            skip = self.skip_proj[nt](torch.cat(layer_outs[nt], dim=-1))
            h_out[nt] = self.norm[nt](h_dict[nt] + skip)
        return h_out


# =============================================================================
# LAYER 2 — HIERARCHICAL ONTOLOGY PROPAGATION  (CHANGE I adds the diag side)
# =============================================================================

class TreeLSTMCell(nn.Module):
    """Unchanged: N-ary Tree-LSTM cell used for both ontology propagations."""

    def __init__(self, d_model):
        super().__init__()
        self.W_i = nn.Linear(d_model * 2, d_model)
        self.W_f = nn.Linear(d_model * 2, d_model)
        self.W_o = nn.Linear(d_model * 2, d_model)
        self.W_u = nn.Linear(d_model * 2, d_model)

    def forward(self, h_node, h_neighbor):
        combined = torch.cat([h_node, h_neighbor], dim=-1)
        i = torch.sigmoid(self.W_i(combined))
        f = torch.sigmoid(self.W_f(combined))
        o = torch.sigmoid(self.W_o(combined))
        u = torch.tanh(self.W_u(combined))
        c = f * h_node + i * u
        return o * torch.tanh(c)


class ProcHierarchyPropagation(nn.Module):
    """
    Bidirectional Tree-LSTM over the procedure ontology (proc<->proc),
    now implemented with DGL relation-subgraph `update_all` instead of
    manual scatter_add -- functionally the same propagation as before,
    cleaner and correctly scoped to just the proc<->proc relations.
    """

    CHILD_ETYPE = ('proc', 'child_of', 'proc')     # child -> parent
    PARENT_ETYPE = ('proc', 'parent_of', 'proc')   # parent -> child

    def __init__(self, d_model, num_passes=2, dropout=0.1):
        super().__init__()
        self.num_passes = num_passes
        self.bottom_up_cell = TreeLSTMCell(d_model)
        self.top_down_cell = TreeLSTMCell(d_model)
        self.fusion = nn.Linear(d_model * 3, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, g, h_proc):
        if self.CHILD_ETYPE not in g.canonical_etypes or g.num_edges(self.CHILD_ETYPE) == 0:
            return h_proc

        h_orig, h_bu, h_td = h_proc, h_proc, h_proc
        sub_up = g[self.CHILD_ETYPE]
        sub_down = g[self.PARENT_ETYPE]

        for _ in range(self.num_passes):
            agg = _weighted_mean_aggregate(sub_up, h_bu, 'w')   # weighted by P(child|parent)
            h_bu = self.bottom_up_cell(h_bu, agg)

        for _ in range(self.num_passes):
            agg = _weighted_mean_aggregate(sub_down, h_td, 'w')
            h_td = self.top_down_cell(h_td, agg)

        h_fused = self.fusion(torch.cat([h_orig, h_bu, h_td], dim=-1))
        return self.norm(h_orig + self.dropout(h_fused))


class DiagHierarchyPropagation(nn.Module):
    """
    CHANGE I — NEW. Bidirectional propagation between 'diag' (leaf) and
    'diag_cat' (ICD9-category ancestor) nodes, using the dataset's
    child_of_category / category_of edges. Same idea as
    ProcHierarchyPropagation, adapted for a two-node-type hierarchy
    (diag_cat has no further ontology level, so this is a single
    bottom-up + single top-down pass rather than a multi-pass loop --
    there's only one hop to propagate across).
    """

    CHILD_ETYPE = ('diag', 'child_of_category', 'diag_cat')   # diag -> diag_cat
    PARENT_ETYPE = ('diag_cat', 'category_of', 'diag')        # diag_cat -> diag

    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.bottom_up_cell = TreeLSTMCell(d_model)   # updates diag_cat from its diag children
        self.top_down_cell = TreeLSTMCell(d_model)    # updates diag from its category
        self.fusion_cat = nn.Linear(d_model * 2, d_model)
        self.fusion_diag = nn.Linear(d_model * 2, d_model)
        self.norm_cat = nn.LayerNorm(d_model)
        self.norm_diag = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, g, h_diag, h_diag_cat):
        if self.CHILD_ETYPE not in g.canonical_etypes or g.num_edges(self.CHILD_ETYPE) == 0:
            return h_diag, h_diag_cat

        sub_up = g[self.CHILD_ETYPE]
        agg_children = _weighted_mean_aggregate(sub_up, h_diag, 'w')   # weighted by P(group|category)
        h_cat_updated = self.bottom_up_cell(h_diag_cat, agg_children)
        h_cat_new = self.norm_cat(
            h_diag_cat + self.dropout(self.fusion_cat(torch.cat([h_diag_cat, h_cat_updated], dim=-1)))
        )

        sub_down = g[self.PARENT_ETYPE]
        agg_parent = _weighted_mean_aggregate(sub_down, h_cat_new, 'w')
        h_diag_updated = self.top_down_cell(h_diag, agg_parent)
        h_diag_new = self.norm_diag(
            h_diag + self.dropout(self.fusion_diag(torch.cat([h_diag, h_diag_updated], dim=-1)))
        )

        return h_diag_new, h_cat_new


# =============================================================================
# LAYER 3 — TEMPORAL VISIT SEQUENCE ENCODING  (uncapped sinusoidal, v4
# Change E carried forward; adapted to read straight from g)
# =============================================================================

class TemporalVisitEncoder(nn.Module):
    """
    Transformer encoder over the sequence of visit nodes, run per-graph
    (visit nodes are stored in chronological order by the dataset within
    each sample). Reads `visits_since_last` straight from
    g.nodes['visit'].data -- no external argument threading needed,
    unlike v3/v4.
    """

    def __init__(self, d_model, num_heads=4, num_layers=2, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads, dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, g, h_dict):
        device = h_dict['visit'].device
        h_visit = h_dict['visit']
        vsl = g.nodes['visit'].data['visits_since_last']
        sizes = g.batch_num_nodes('visit').tolist()

        h_out = h_visit.clone()
        offset = 0
        for size in sizes:
            if size == 0:
                continue
            h_seg = h_visit[offset: offset + size]
            vsl_seg = vsl[offset: offset + size].float()

            position_vals = torch.arange(size, device=device).float()
            pos_enc = sinusoidal_position_encoding(position_vals, self.d_model, device)
            decay_enc = sinusoidal_position_encoding(vsl_seg, self.d_model, device)

            h_in = self.dropout(h_seg + pos_enc + decay_enc)
            h_enc = self.transformer(h_in.unsqueeze(0)).squeeze(0)
            h_enc = self.norm(h_enc)

            h_out[offset: offset + size] = h_enc
            offset += size

        h_dict_new = dict(h_dict)
        h_dict_new['visit'] = h_out
        return h_dict_new


# =============================================================================
# LAYER 4 — HOSPITAL-CONDITIONED CROSS-ATTENTION  (CHANGE L)
# =============================================================================

class HospitalCrossAttention(nn.Module):
    """
    Every non-hospital node attends to its own graph's single hospital
    anchor node. CHANGE L: since the dataset guarantees exactly one
    'hospital' node per graph, h_dict['hospital'] is already
    [batch_size, d_model] -- no per-graph mean-pool or manual offset loop
    needed (unlike v3/v4, which had to search a mixed homogeneous node
    list for "the" hospital node per graph). Keys/values are computed
    once per batch and repeat_interleave'd to each node type's per-graph
    node counts.
    """

    def __init__(self, d_model, ntypes, num_heads=4, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.target_ntypes = [nt for nt in ntypes if nt != 'hospital']

        self.W_Q = nn.ModuleDict({nt: nn.Linear(d_model, d_model, bias=False) for nt in self.target_ntypes})
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.out = nn.ModuleDict({nt: nn.Linear(d_model, d_model) for nt in self.target_ntypes})
        self.norm = nn.ModuleDict({nt: nn.LayerNorm(d_model) for nt in self.target_ntypes})
        self.drop = nn.Dropout(dropout)

    def forward(self, g, h_dict):
        h_hosp = h_dict['hospital']                                    # [B, d_model], 1 per graph
        K = self.W_K(h_hosp).view(-1, self.num_heads, self.d_head)     # [B, heads, d_head]
        V = self.W_V(h_hosp).view(-1, self.num_heads, self.d_head)     # [B, heads, d_head]
        scale = math.sqrt(self.d_head)

        h_out = dict(h_dict)
        for nt in self.target_ntypes:
            counts = g.batch_num_nodes(nt)                              # [B]
            K_bc = K.repeat_interleave(counts, dim=0)                   # [N_nt, heads, d_head]
            V_bc = V.repeat_interleave(counts, dim=0)

            h_nt = h_dict[nt]
            Q = self.W_Q[nt](h_nt).view(-1, self.num_heads, self.d_head)

            attn_sc = (Q * K_bc).sum(-1, keepdim=True) / scale          # [N_nt, heads, 1]
            attn_w = torch.sigmoid(attn_sc)

            context = (attn_w * V_bc).reshape(-1, self.d_model)
            context = self.drop(self.out[nt](context))
            h_out[nt] = self.norm[nt](h_nt + context)

        return h_out


# =============================================================================
# (LAYER 5 — GRAPH INFOMAX CONTRASTIVE REGULARIZATION — REMOVED)
# =============================================================================


# =============================================================================
# LAYER 6 — MULTI-GRANULARITY READOUT  (extended with a diag_cat stream)
# =============================================================================

class AttentionPooling(nn.Module):
    """Attention-weighted pooling over a set of node representations."""

    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model
        self.attn = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, h, mask=None, empty_zero=False):
        """
        empty_zero (B1): when True and a mask is given but selects NO node,
        return a zero vector. Default False keeps the original behavior
        (fall back to pooling every node) for the existing streams.
        """
        if h.size(0) == 0:
            return torch.zeros(self.d_model, device=h.device)
        if empty_zero and mask is not None and not mask.any():
            return torch.zeros(self.d_model, device=h.device, dtype=h.dtype)
        scores = self.attn(h).squeeze(-1)
        if mask is not None and mask.any():
            scores = scores.masked_fill(~mask, float('-inf'))
        weights = F.softmax(scores, dim=0)
        return (weights.unsqueeze(-1) * h).sum(0)


def _segment_attention_pool(h, sizes, pool_module, mask=None, empty_zero=False):
    """Applies `pool_module` independently within each per-graph segment."""
    outs = []
    offset = 0
    for size in sizes:
        h_seg = h[offset: offset + size]
        m_seg = mask[offset: offset + size] if mask is not None else None
        outs.append(pool_module(h_seg, m_seg, empty_zero=empty_zero))
        offset += size
    return torch.stack(outs, dim=0)


class MultiGranularityReadout(nn.Module):
    """
    Layer 6: 9-stream pooling readout (7 in v5, 5 in the pre-v4 encoder).

    Stream 1: Current-visit diag nodes  (is_new OR visits_since_last<0.3)
    Stream 2: Full-history diag nodes
    Stream 3: Diag-category nodes        [CHANGE I's ontology level]
    Stream 4: Proc root nodes            (is_root == 1)
    Stream 5: Proc leaf nodes            (is_leaf == 1)
    Stream 6: Visit trajectory (current + full pooled, fused)
    Stream 7: Hospital context           (exactly 1 node/graph -- no pooling needed)
    Stream 8: Past-medication history    [NEW, A1] all REAL past med nodes
    Stream 9: Last-visit medications     [NEW, A2] in_last_visit > 0.5
              (streams 8 and 9 return a ZERO vector when empty -- B1)
    """

    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.d_model = d_model

        self.pool_diag_curr = AttentionPooling(d_model)
        self.pool_diag_hist = AttentionPooling(d_model)
        self.pool_diag_cat = AttentionPooling(d_model)     # NEW
        self.pool_proc_root = AttentionPooling(d_model)
        self.pool_proc_leaf = AttentionPooling(d_model)
        self.pool_visit_curr = AttentionPooling(d_model)
        self.pool_visit_hist = AttentionPooling(d_model)

        self.pool_med_hist = AttentionPooling(d_model)     # NEW (A1)
        self.pool_med_last = AttentionPooling(d_model)     # NEW (A2)

        self.visit_fusion = nn.Linear(d_model * 2, d_model)

        self.out_mlp = nn.Sequential(
            nn.LayerNorm(d_model * 9),
            nn.Linear(d_model * 9, d_model * 3),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 3, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, g, h_dict):
        diag_sizes = g.batch_num_nodes('diag').tolist()
        diagcat_sizes = g.batch_num_nodes('diag_cat').tolist()
        proc_sizes = g.batch_num_nodes('proc').tolist()
        visit_sizes = g.batch_num_nodes('visit').tolist()

        nd = g.nodes['diag'].data
        curr_diag_mask = (nd['is_new'] > 0.3) | (nd['visits_since_last'] < 0.3)
        h_diag_curr = _segment_attention_pool(h_dict['diag'], diag_sizes, self.pool_diag_curr, curr_diag_mask)
        h_diag_hist = _segment_attention_pool(h_dict['diag'], diag_sizes, self.pool_diag_hist, None)

        h_diagcat = _segment_attention_pool(h_dict['diag_cat'], diagcat_sizes, self.pool_diag_cat, None)

        npx = g.nodes['proc'].data
        h_proc_root = _segment_attention_pool(h_dict['proc'], proc_sizes, self.pool_proc_root, npx['is_root'] > 0.5)
        h_proc_leaf = _segment_attention_pool(h_dict['proc'], proc_sizes, self.pool_proc_leaf, npx['is_leaf'] > 0.5)

        nv = g.nodes['visit'].data
        curr_v_mask = (nv['visits_since_last'] < 0.3)
        h_visit_curr = _segment_attention_pool(h_dict['visit'], visit_sizes, self.pool_visit_curr, curr_v_mask)
        h_visit_hist = _segment_attention_pool(h_dict['visit'], visit_sizes, self.pool_visit_hist, None)
        h_visit = self.visit_fusion(torch.cat([h_visit_curr, h_visit_hist], dim=-1))

        h_hosp = h_dict['hospital']   # [B, d_model] already -- CHANGE L

        # ---- A1 / A2 / B1: medication streams (zero vector if nothing selected) ----
        med_sizes = g.batch_num_nodes('med').tolist()
        nm = g.nodes['med'].data
        real_med = nm['token_primary'] > 0                         # excludes the inert dummy node
        last_med = real_med & (nm['in_last_visit'] > 0.5)
        h_med_hist = _segment_attention_pool(h_dict['med'], med_sizes, self.pool_med_hist,
                                             real_med, empty_zero=True)
        h_med_last = _segment_attention_pool(h_dict['med'], med_sizes, self.pool_med_last,
                                             last_med, empty_zero=True)

        h_patient = self.out_mlp(torch.cat(
            [h_diag_curr, h_diag_hist, h_diagcat, h_proc_root, h_proc_leaf, h_visit, h_hosp,
             h_med_hist, h_med_last],
            dim=-1,
        ))
        return h_patient


# =============================================================================
# FULL ENCODER — HMTE v6
# =============================================================================

class HMTEEncoder(nn.Module):
    """
    HMTE: Heterogeneous Multi-relational Temporal Encoder (v6, medication-aware)

    Full pipeline, all layers heterograph-native:
      Layer 0 : NodeInitializer          (per-ntype schema, reads straight from g)
      Layer 1 : HeteroRelationalGAT x N  (47 canonical relations, edge_softmax per relation)
      Layer 2 : ProcHierarchyPropagation + DiagHierarchyPropagation (bidir Tree-LSTM, both ontologies)
      Layer 3 : TemporalVisitEncoder     (visit sequence Transformer, per-graph, uncapped sinusoidal)
      Layer 4 : HospitalCrossAttention   (per-graph, hospital ntype guaranteed 1 node/graph)
      Layer 6 : MultiGranularityReadout  (9-stream pooling -> patient vector)
    (Layer 5, the InfoMax contrastive regularizer, has been removed.)
    """

    def __init__(
        self,
        diag_code_vocab_size,   # REQUIRED: len(vocab['diag_code']) + 1
        diag_cat_vocab_size,    # REQUIRED: len(vocab['diag_cat']) + 1
        proc_vocab_size,        # REQUIRED: len(vocab['proc_text']) + 1
        hosp_vocab_size,        # REQUIRED: len(vocab.get('hospital', {})) + 1
        med_vocab_size,         # REQUIRED (EN-R2): MED_SIZE + 1  (row = med_id + 1)
        d_model=300,
        num_rgat_layers=3,
        num_rgat_heads=4,
        num_tree_passes=2,
        num_transformer_heads=4,
        num_transformer_layers=2,
        num_cross_attn_heads=4,
        time2vec_dim=8,             # must match the dataset's time2vec_dim
        dropout=0.1,
    ):
        super().__init__()
        self.d_model = d_model

        self.node_init = NodeInitializer(
            d_model=d_model,
            diag_code_vocab_size=diag_code_vocab_size,
            diag_cat_vocab_size=diag_cat_vocab_size,
            proc_vocab_size=proc_vocab_size,
            hosp_vocab_size=hosp_vocab_size,
            med_vocab_size=med_vocab_size,
            time2vec_dim=time2vec_dim,
            dropout=dropout,
        )

        self.rgat = HeteroRelationalGAT(
            d_model=d_model,
            canonical_etypes=CANONICAL_ETYPES,
            ntypes=NODE_TYPES,
            num_heads=num_rgat_heads,
            num_layers=num_rgat_layers,
            dropout=dropout,
        )

        self.proc_hierarchy = ProcHierarchyPropagation(d_model, num_tree_passes, dropout)
        self.diag_hierarchy = DiagHierarchyPropagation(d_model, dropout)

        self.temporal = TemporalVisitEncoder(
            d_model=d_model,
            num_heads=num_transformer_heads,
            num_layers=num_transformer_layers,
            dropout=dropout,
        )

        self.hosp_attn = HospitalCrossAttention(
            d_model=d_model,
            ntypes=NODE_TYPES,
            num_heads=num_cross_attn_heads,
            dropout=dropout,
        )

        self.readout = MultiGranularityReadout(d_model=d_model, dropout=dropout)

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0, std=0.02)
                if module.padding_idx is not None:
                    module.weight.data[module.padding_idx].zero_()
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    # ---- D: medication-embedding access / weight tying -------------------
    @property
    def med_embed(self):
        """The encoder's medication token embedding (nn.Embedding, MED_SIZE+1 rows)."""
        return self.node_init.med_embed

    def get_med_embedding_weight(self):
        """[MED_SIZE, d_model]; row i is medication id i (padding row 0 dropped)."""
        return self.node_init.med_embed.weight[1:]

    def tie_med_embedding(self, weight):
        """
        Share the encoder's med embedding with an external parameter, e.g. a
        decoder / output-head medication embedding. `weight` must be an
        nn.Parameter of shape [MED_SIZE + 1, d_model] laid out like this
        encoder's table (row 0 = padding, row i + 1 = med id i). Call this
        BEFORE creating the optimizer. Not called anywhere by default.
        """
        emb = self.node_init.med_embed
        assert weight.shape == emb.weight.shape, (
            f"tie_med_embedding: expected {tuple(emb.weight.shape)}, got {tuple(weight.shape)}")
        emb.weight = weight

    def forward(self, g, return_med_nodes=False, return_node_embeddings=False):
        """
        g               : DGL batched heterograph (from collate_batch of
                          patient_graph_construction_v5.py)
        return_med_nodes: bool (C) -- also return the final med-node outputs
        return_node_embeddings: bool (v6.1) -- also return `node_out`, the final
                          per-node embeddings {ntype: [N_ntype, d_model]} for the
                          v7 decoder's node-level cross-attention

        Returns (progressive; flags off -> just h_patient):
          h_patient                                  [B, d_model]
          + med_out   if return_med_nodes            (dict, below)
          + node_out  if return_node_embeddings      (dict {ntype: [N_ntype, d_model]})
          e.g. (h_patient, med_out, node_out) with both flags on.
        med_out is a dict:
            'h_med'           [N_med, d_model]  final med-node embeddings
            'med_ids'         [N_med] long      med_id (= token_primary - 1);
                                                -1 for the inert dummy node
            'valid'           [N_med] bool      med_ids >= 0
            'graph_idx'       [N_med] long      index in the batch (0..B-1)
            'in_last_visit'   [N_med] float     1.0 if given in the last past visit
            'batch_num_nodes' [B] long          med nodes per graph
        """
        h = self.node_init(g)                                       # Layer 0
        h = self.rgat(g, h)                                         # Layer 1

        h['proc'] = self.proc_hierarchy(g, h['proc'])                # Layer 2a
        h['diag'], h['diag_cat'] = self.diag_hierarchy(g, h['diag'], h['diag_cat'])   # Layer 2b

        h = self.temporal(g, h)                                     # Layer 3
        h = self.hosp_attn(g, h)                                    # Layer 4

        h_patient = self.readout(g, h)                               # Layer 6

        outputs = [h_patient]
        if return_med_nodes:                                         # C
            counts = g.batch_num_nodes('med')
            tok = g.nodes['med'].data['token_primary']
            med_ids = tok.long() - 1                                  # dummy (token 0) -> -1
            graph_idx = torch.repeat_interleave(
                torch.arange(counts.size(0), device=counts.device), counts)
            med_out = {
                'h_med': h['med'],
                'med_ids': med_ids,
                'valid': med_ids >= 0,
                'graph_idx': graph_idx,
                'in_last_visit': g.nodes['med'].data['in_last_visit'],
                'batch_num_nodes': counts,
            }
            outputs.append(med_out)

        if return_node_embeddings:                                   # v6.1
            outputs.append({nt: h[nt] for nt in NODE_OUT_TYPES})

        return outputs[0] if len(outputs) == 1 else tuple(outputs)


# =============================================================================
# USAGE EXAMPLE  (matches patient_graph_v4.py's collate_batch exactly)
# =============================================================================
"""
encoder = HMTEEncoder(
    diag_code_vocab_size = len(vocab['diag_code']) + 1,
    diag_cat_vocab_size  = len(vocab['diag_cat']) + 1,
    proc_vocab_size      = len(vocab['proc_text']) + 1,
    hosp_vocab_size      = len(vocab.get('hospital', {})) + 1,
    med_vocab_size       = MED_SIZE + 1,   # EN-R2: row = med_id + 1, row 0 = padding
    d_model              = 256,
    num_rgat_layers      = 3,
    num_rgat_heads       = 4,
    num_tree_passes      = 2,
    num_transformer_heads  = 4,
    num_transformer_layers = 2,
    num_cross_attn_heads   = 4,
    time2vec_dim         = 8,     # must match PatientGraphDataset(time2vec_dim=...)
    dropout              = 0.1,
).to(device)

for batch in train_loader:
    g, labels, prev_meds, hids, indices = batch   # patient_graph_construction_v5.collate_batch's 5-tuple
    g = g.to(device)
    labels = labels.to(device)
    prev_meds = prev_meds.to(device)

    h_patient = encoder(g)
    # h_patient : [B, d_model] -> pass to your medication-prediction head

    # (C) optional: also get the final med-node outputs for a decoder copy mechanism
    # h_patient, med_out = encoder(g, return_med_nodes=True)

    # (v6.1) what the v7 decoder consumes -- med_out (B3) AND per-node embeddings (cross-attention):
    # h_patient, med_out, node_out = encoder(g, return_med_nodes=True, return_node_embeddings=True)

# (D) optional weight tying with a decoder/output-head embedding (table of
# shape [MED_SIZE + 1, d_model], row 0 = padding), BEFORE building the optimizer:
#   encoder.tie_med_embedding(decoder.med_embedding.weight)
"""

# New Longitudinal based Patient Graph Encoder (v6.1 — heterogeneous + medication, no InfoMax, node embeddings out)
################################################
################################################
################################################


#####################################################################
#####################################################################
############ Longitudinal Hospital-Adaptive Decoder — v7 (node-level cross-attention)
"""
=============================================================================
MODIFIED HOSPITAL-ADAPTIVE DECODER  (v7 = v6 + NODE-LEVEL CROSS-ATTENTION)
=============================================================================

NEW IN v7 — DRUG TOKENS ATTEND TO THE PATIENT'S GRAPH NODES
-----------------------------------------------------------
PROBLEM (v6): the cross-attention keys/values were ONE patient token [B, 1, d].
A softmax over a single key is always exactly 1, so
  * every drug received the same vector  W_o W_v patient_token,
  * the drug-specific query had no effect, and
  * `hosp_cross_bias` (an additive bias on the attention scores) had exactly
    zero effect and zero gradient.

FIX (v7): the keys/values are now a SET of tokens per patient:
    [ patient token | diag nodes | proc nodes | visit nodes ]      -> [B, Nk, d]
taken from the encoder's FINAL node embeddings. Graphs have different numbers
of nodes, so the set is padded to Nk = 1 + max_b(#nodes_b) and the padded
slots are masked with -inf. The patient token is always present, so no row of
the softmax is ever fully masked (graphs with zero nodes stay NaN-free).

  * each drug now computes its own attention distribution over the patient's
    diagnoses / procedures / visits (e.g. insulin -> diabetes nodes);
  * a learned key-TYPE embedding (diag / proc / visit) is added to the node
    keys (the patient token, always slot 0, gets none);
  * `hosp_cross_bias` is now a per-hospital, per-head, per-key-TYPE bias on the
    attention logits ("hospital X looks more at procedures"). Because there is
    more than one key, it finally has an effect and receives a gradient. It is
    zero-initialised, i.e. neutral at the start.

NEW ARGUMENT:  forward(..., node_out=None)
    node_out : dict  ntype -> [N_ntype, d]  tensor, row-aligned with
               g.nodes[ntype] (the FINAL encoder embeddings of that node type).
               Keys used: those in `cross_node_types` (default diag, proc,
               visit). Missing keys are skipped.
    node_out=None -> the old single-patient-token behaviour (numerically
               identical to v6 outputs; verified in the tests).

    The ENCODER provides it: HMTEEncoder.forward(g, return_node_embeddings=True)
    (patient_graph_encoder_v6.py, v6.1) -- see the USAGE EXAMPLE at the bottom.

PLACEHOLDER NODES: the dataset (patient_graph_construction_v5.py, change I1)
flags its inert dummy nodes with `g.nodes[ntype].data['is_pad'] = 1.0`; those
nodes are masked out of the cross-attention keys. If the flag is absent (older
dataset) every node is treated as real.

LEAKAGE: unchanged. The diag/proc/visit nodes are inputs the encoder already
pools into `patient_emb`; the label never enters the decoder.

INSPECTION: set `decoder.store_cross_attn = True` before a forward pass; then
`decoder.last_cross_attn` (list per layer of [B, H, M, Nk]),
`decoder.last_key_types` ([B, Nk]; 0 = patient, 1.. = cross_node_types order) and
`decoder.last_key_pad` ([B, Nk], True = padding) are available.

CHECKPOINTS: new parameters (node_proj, node_norm, key_type_emb) and
`hosp_cross_bias` changed shape ([heads] -> [heads * num_key_types]) -> v6
decoder checkpoints do not load strictly into v7.

-----------------------------------------------------------------------------
v6 NOTES (retained): MEDICATION HISTORY
(A1, A2, A3, B1, B2, B3, B4, C1, D1, E2, F1, F2, G1; E1 deferred to the LOSS
section, so DualScorerAuxLoss is intentionally UNCHANGED)

A1  prev_med  [B, M] : meds of the last past visit (dataset `prev_med`, else
                       derived from the graph's `in_last_visit`).
A2  hist_med  [B, M] : meds given in ANY earlier visit (from the med nodes).
A3  hist_feats[B,M,5]: [in_last_visit, any_prior, freq, log1p(visits_since_last),
                        idf], zero for never-given drugs.
B1  HospitalCopyPrior: logits += s_prev*prev_med + s_hist*(hist_med - prev_med)
B2  drug_tokens += hist_proj(hist_feats)
B3  graph-contextual med embeddings (`med_out`) fused into drug tokens by a gate
B4  fusion gate bias from hist_med (a initialised to +1)
C1  longitudinal scalar contract 4 -> 8 (NUM_LONG_FEATS)
D1  weight tying: decoder owns `med_table` [M+1, d]; call tie_to_encoder()
    BEFORE building the optimizer
E2  prior_drug_mask = decoder.compute_prior_drug_mask(g)
F1  medication id 0 is no longer dropped from the frequency statistics
F2  all builders use the dataset's parse_med_ids
G1  forward(patient_emb, hosp_ids, g, prev_med=None, med_out=None, node_out=None)

v5 NOTES (retained): FIX 5 -- longitudinal scalars are read straight from the
batched dgl heterograph (diag/proc/visit node data) with dgl.sum_nodes /
dgl.mean_nodes, no per-graph Python loop.
=============================================================================
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl

# F2: use the dataset's own medication parser so that every statistic here is
# computed from EXACTLY the same drug ids as the label.
try:
    from patient_graph_construction_v5 import parse_med_ids
except ImportError:      # same logic, used if the dataset module is not importable
    import ast
    import re
    import numpy as _np

    def _parse_field(raw):
        if raw is None:
            return []
        if isinstance(raw, (list, tuple)):
            return [str(x).strip() for x in raw if x is not None]
        if isinstance(raw, _np.ndarray):
            return [str(x).strip() for x in raw.tolist() if x is not None]
        if isinstance(raw, str):
            s = raw.strip()
            if s == "" or s.lower() in ("nan", "none"):
                return []
            quoted = re.findall(r"'([^']*)'", s)
            if quoted:
                return [q.strip() for q in quoted if q.strip() != ""]
            try:
                val = ast.literal_eval(s)
                if isinstance(val, (list, tuple)):
                    return [str(x).strip() for x in val if x is not None]
            except Exception:
                pass
            return [x.strip() for x in s.split(',') if x.strip()]
        return [str(raw).strip()]

    def _normalize_med_token(m):
        if m is None:
            return None
        try:
            f = float(str(m).strip())
            return int(f) if f.is_integer() else f
        except Exception:
            return str(m).strip()

    def parse_med_ids(raw_med, vocab_med):
        ids = []
        for m in [_normalize_med_token(t) for t in _parse_field(raw_med) if t is not None]:
            if m in vocab_med:
                ids.append(vocab_med[m]); continue
            if str(m) in vocab_med:
                ids.append(vocab_med[str(m)]); continue
            try:
                if isinstance(m, int) and float(m) in vocab_med:
                    ids.append(vocab_med[float(m)])
            except Exception:
                pass
        return ids


# C1 / A3 constants
NUM_MED_LONG_FEATS = 4                       # medication scalars added to the contract
NUM_LONG_FEATS     = 4 + NUM_MED_LONG_FEATS  # 4 diag/proc/visit scalars + 4 med scalars
NUM_HIST_FEATS     = 5                       # per-drug history features (A3)

# v7: node types that form the cross-attention memory (key-type id = index + 1;
# id 0 is the patient token).
DEFAULT_CROSS_NODE_TYPES = ('diag', 'proc', 'visit')


# =============================================================================
# COMPONENT 1 — DRUG CO-PRESCRIPTION GRAPH ATTENTION BIAS   (unchanged)
# =============================================================================

class DrugCoPrescriptionBias(nn.Module):
    """
    Converts a precomputed drug co-prescription matrix into
    a learnable attention bias for drug self-attention.

    co_matrix[i,j] = frequency of drug_i and drug_j co-prescribed
                     across training corpus (normalized 0-1)

    This gives the drug self-attention a structural prior:
    drugs frequently co-prescribed attend to each other more strongly.
    """

    def __init__(self, med_size, num_heads):
        super().__init__()
        self.med_size  = med_size
        self.num_heads = num_heads

        self.bias_proj = nn.Linear(1, num_heads, bias=False)
        self.head_scale = nn.Parameter(torch.ones(1, num_heads, 1, 1) * 0.1)

    def forward(self, co_matrix):
        """
        co_matrix : [M, M]  normalized co-prescription frequencies
        Returns   : [1, num_heads, M, M]  attention bias
        """
        bias = self.bias_proj(co_matrix.unsqueeze(-1))          # [M, M, H]
        bias = bias.permute(2, 0, 1).unsqueeze(0)              # [1, H, M, M]
        bias = self.head_scale * bias
        return bias   # [1, H, M, M]


# =============================================================================
# COMPONENT 2 — HOSPITAL FORMULARY EMBEDDING   (unchanged from v4)
# =============================================================================

class HospitalFormularyEmbedding(nn.Module):
    """
    Encodes hospital-specific drug formulary preferences.
    Used to directly condition drug tokens at initialization,
    before they enter the transformer.

    Three hospital-specific signals combine here:
      - gamma_U/beta_U : low-rank, reconstructed through SHARED
                         projections gamma_V/beta_V -> multiplicative/
                         additive FiLM, bottlenecked to a shared basis.
      - formulary_emb  : full-width, no shared projection at all
                         -> additive shift, the least-constrained
                         hospital-specific signal in this module.
    """

    def __init__(self, num_hospitals, emb_dim, med_size):
        super().__init__()
        self.emb_dim  = emb_dim
        self.med_size = med_size

        self.formulary_emb = nn.Embedding(num_hospitals, emb_dim)

        rank = emb_dim // 8
        self.gamma_U = nn.Embedding(num_hospitals, rank)
        self.gamma_V = nn.Linear(rank, emb_dim, bias=False)
        self.beta_U  = nn.Embedding(num_hospitals, rank)
        self.beta_V  = nn.Linear(rank, emb_dim, bias=False)

        self.drug_norm = nn.LayerNorm(emb_dim)

    def forward(self, drug_tokens, hosp_ids):
        """
        drug_tokens : [B, M, d]  drug token matrix
        hosp_ids    : [B]        hospital integer ids
        Returns     : [B, M, d]  hospital-conditioned drug tokens
        """
        gamma_h     = self.gamma_V(self.gamma_U(hosp_ids))   # [B, d]
        beta_h      = self.beta_V(self.beta_U(hosp_ids))     # [B, d]
        formulary_h = self.formulary_emb(hosp_ids)           # [B, d]

        gamma_h     = gamma_h.unsqueeze(1)
        beta_h      = beta_h.unsqueeze(1)
        formulary_h = formulary_h.unsqueeze(1)

        drug_tokens = self.drug_norm(drug_tokens)
        drug_tokens = drug_tokens * (1 + gamma_h) + beta_h + formulary_h

        return drug_tokens   # [B, M, d]


# =============================================================================
# COMPONENT 3 — ENHANCED DRUG GRAPH TRANSFORMER   (CHANGED in v7)
# =============================================================================

class EnhancedDrugGraphTransformer(nn.Module):
    """
    Drug transformer with
      1. NODE-LEVEL cross-attention (v7): drug tokens (queries) attend to a
         padded set of patient tokens [patient | diag | proc | visit] (keys /
         values), with
           - a padding mask (-inf on padded slots),
           - a per-hospital, per-head, per-key-TYPE bias on the attention logits.
      2. Co-prescription attention bias on drug self-attention.
      3. Pre-norm architecture.
    """

    def __init__(self, dim, heads, layers, dropout, med_size, num_hospitals,
                 num_key_types=1):
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by heads ({heads})")
        self.dim            = dim
        self.heads          = heads
        self.med_size       = med_size
        self.num_layers     = layers
        self.num_key_types  = num_key_types      # incl. the patient token type (id 0)

        self.layers = nn.ModuleList()
        for _ in range(layers):
            self.layers.append(nn.ModuleDict({
                "norm_q":    nn.LayerNorm(dim),
                "norm_kv":   nn.LayerNorm(dim),
                "norm_self": nn.LayerNorm(dim),
                "norm_ff":   nn.LayerNorm(dim),

                "cross_attn": nn.MultiheadAttention(
                    embed_dim   = dim,
                    num_heads   = heads,
                    dropout     = dropout,
                    batch_first = True,
                ),

                "self_attn": nn.MultiheadAttention(
                    embed_dim   = dim,
                    num_heads   = heads,
                    dropout     = dropout,
                    batch_first = True,
                ),

                "ff": nn.Sequential(
                    nn.Linear(dim, dim * 4),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(dim * 4, dim),
                    nn.Dropout(dropout),
                ),

                # hospital embedding -> one bias per (head, key type)
                # output layout: [heads, num_key_types] flattened head-major
                "hosp_cross_bias": nn.Linear(dim, heads * num_key_types, bias=False),
            }))

        self.copres_scales = nn.ParameterList([
            nn.Parameter(torch.tensor(0.1))
            for _ in range(layers)
        ])

        self.final_norm = nn.LayerNorm(dim)

    def forward(
        self,
        memory,               # [B, Nk, d]   cross-attention keys/values (patient + nodes)
        key_types,            # [B, Nk]      long, key-type id of every memory slot
        key_pad,              # [B, Nk]      bool, True = padded slot (ignored)
        drug_tokens,          # [B, M, d]
        hosp_emb,             # [B, d]       hospital embedding
        copres_bias,          # [1, H, M, M] co-prescription attention bias
        return_attn=False,    # also return the per-layer cross-attention maps
    ):
        x  = drug_tokens
        B  = x.size(0)
        M  = x.size(1)
        Nk = memory.size(1)
        H  = self.heads
        T  = self.num_key_types

        attn_maps = []
        type_idx  = key_types.unsqueeze(1).expand(B, H, Nk)      # [B, H, Nk]
        pad_b     = key_pad.unsqueeze(1)                         # [B, 1, Nk]

        for layer_idx, layer in enumerate(self.layers):

            # ---- Cross-Attention: every drug attends to the patient's nodes ----
            q  = layer["norm_q"](x)                               # [B, M, d]
            kv = layer["norm_kv"](memory)                         # [B, Nk, d]

            type_bias = layer["hosp_cross_bias"](hosp_emb).view(B, H, T)   # [B, H, T]
            key_bias  = type_bias.gather(2, type_idx)                      # [B, H, Nk]
            key_bias  = key_bias.masked_fill(pad_b, float('-inf'))         # mask padding
            cross_mask = (key_bias.unsqueeze(2)                            # [B, H, 1, Nk]
                                  .expand(B, H, M, Nk)
                                  .reshape(B * H, M, Nk))                  # index = b*H + h

            cross_out, attn_w = layer["cross_attn"](
                q, kv, kv,
                attn_mask            = cross_mask,
                need_weights         = return_attn,
                average_attn_weights = False,
            )
            if return_attn:
                attn_maps.append(attn_w)                          # [B, H, M, Nk]
            x = x + cross_out

            # ---- Self-Attention: drug tokens attend to each other ----
            s = layer["norm_self"](x)

            if copres_bias is not None:
                cp_bias = copres_bias.expand(B, -1, -1, -1)
                cp_bias = cp_bias.reshape(B * H, M, M)
                cp_bias = self.copres_scales[layer_idx] * cp_bias
            else:
                cp_bias = None

            self_out, _ = layer["self_attn"](
                s, s, s,
                attn_mask = cp_bias,
                need_weights = False,
            )
            x = x + self_out

            # ---- FFN ----
            f = layer["norm_ff"](x)
            x = x + layer["ff"](f)

        out = self.final_norm(x)                                  # [B, M, d]
        if return_attn:
            return out, attn_maps
        return out


# =============================================================================
# COMPONENT 4 — LONGITUDINAL-AWARE DUAL DRUG SCORER   (unchanged)
# =============================================================================

class LongitudinalDualScorer(nn.Module):
    """
    Chronic scorer : for continuation medications (is_recurring signal)
    Acute scorer   : for new medications (is_new_this_visit signal)
    Gated fusion of both scores per drug. Both scorers use MoE internally.
    """

    def __init__(self, emb_dim, med_size, num_experts=4, dropout=0.1):
        super().__init__()
        self.emb_dim     = emb_dim
        self.med_size    = med_size
        self.num_experts = num_experts

        self.chronic_experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(emb_dim, emb_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(emb_dim * 2, 1),
            )
            for _ in range(num_experts)
        ])

        self.acute_experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(emb_dim, emb_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(emb_dim * 2, 1),
            )
            for _ in range(num_experts)
        ])

        self.chronic_router = nn.Sequential(
            nn.Linear(emb_dim, num_experts),
            nn.Softmax(dim=-1),
        )
        self.acute_router = nn.Sequential(
            nn.Linear(emb_dim, num_experts),
            nn.Softmax(dim=-1),
        )

        self.longitudinal_proj = nn.Sequential(
            nn.Linear(NUM_LONG_FEATS, emb_dim),   # C1: 4 + 4 longitudinal scalars
            nn.GELU(),
            nn.Linear(emb_dim, emb_dim),
        )

        self.chronic_context = nn.Linear(emb_dim * 2, emb_dim)
        self.acute_context   = nn.Linear(emb_dim * 2, emb_dim)

        # (kept as Sequential so the state_dict keys are unchanged; B4 reads
        # the pre-sigmoid logits through fusion_gate[0])
        self.fusion_gate = nn.Sequential(
            nn.Linear(emb_dim, med_size),
            nn.Sigmoid(),
        )

        # B4: per-drug bias on the gate logit from "was this drug given before".
        # a > 0 at init: previously given drugs lean to the CHRONIC scorer.
        self.gate_hist_scale = nn.Parameter(torch.tensor(1.0))
        self.gate_hist_bias  = nn.Parameter(torch.tensor(0.0))

        self.drug_norm = nn.LayerNorm(emb_dim)

    def forward(
        self,
        drug_context,           # [B, M, d]   drug representations from transformer
        patient_emb,            # [B, d]       patient representation
        is_recurring,           # [B]          fraction of recurring diag/proc nodes
        is_new_this_visit,      # [B]          fraction of new-this-visit diag/proc nodes
        visit_depth,            # [B]          total visits in history
        history_richness,       # [B]          fraction of diag/proc nodes that are recurring
        med_long=None,          # [B, NUM_MED_LONG_FEATS]  medication scalars (C1); zeros if None
        hist_med=None,          # [B, M]       any-earlier-visit multi-hot (B4); skipped if None
    ):
        """
        Returns logits [B, M]
        """
        B, M, D = drug_context.shape
        device  = drug_context.device

        drug_context = self.drug_norm(drug_context)   # [B, M, d]

        long_feats = torch.stack([
            is_recurring,
            is_new_this_visit,
            visit_depth,
            history_richness,
        ], dim=-1)                                     # [B, 4]
        if med_long is None:
            med_long = torch.zeros(B, NUM_MED_LONG_FEATS, device=device, dtype=long_feats.dtype)
        long_feats = torch.cat([long_feats, med_long], dim=-1)   # [B, NUM_LONG_FEATS]  (C1)
        long_emb   = self.longitudinal_proj(long_feats)  # [B, d]

        chronic_ctx = self.chronic_context(
            torch.cat([patient_emb, long_emb], dim=-1)
        )                                              # [B, d]

        acute_ctx   = self.acute_context(
            torch.cat([patient_emb, long_emb], dim=-1)
        )                                              # [B, d]

        chronic_w   = self.chronic_router(chronic_ctx)  # [B, num_experts]
        acute_w     = self.acute_router(acute_ctx)      # [B, num_experts]

        chronic_scores_per_expert = torch.stack([
            expert(drug_context).squeeze(-1)
            for expert in self.chronic_experts
        ], dim=-1)                                     # [B, M, num_experts]

        chronic_logits = (
            chronic_scores_per_expert *
            chronic_w.unsqueeze(1)
        ).sum(-1)                                      # [B, M]

        acute_scores_per_expert = torch.stack([
            expert(drug_context).squeeze(-1)
            for expert in self.acute_experts
        ], dim=-1)                                     # [B, M, num_experts]

        acute_logits = (
            acute_scores_per_expert *
            acute_w.unsqueeze(1)
        ).sum(-1)                                      # [B, M]

        gate_logit = self.fusion_gate[0](patient_emb)  # [B, M]  pre-sigmoid
        if hist_med is not None:                        # B4
            gate_logit = gate_logit + self.gate_hist_scale * hist_med + self.gate_hist_bias
        gate = torch.sigmoid(gate_logit)               # [B, M]

        logits = gate * chronic_logits + (1 - gate) * acute_logits  # [B, M]

        return logits, chronic_logits, acute_logits    # [B,M], [B,M], [B,M]


# =============================================================================
# COMPONENT 5 — ENRICHED LOW-RANK HOSPITAL ADAPTER   (unchanged)
# =============================================================================

class EnrichedHospitalAdapter(nn.Module):
    """
    U(hospital) x V(patient_emb + longitudinal_context) + longitudinal gate
    + hospital-specific drug frequency prior.
    """

    def __init__(self, num_hospitals, emb_dim, med_size,
                 rank=None, dropout=0.1):
        super().__init__()
        self.emb_dim  = emb_dim
        self.med_size = med_size
        rank          = rank or (emb_dim // 8)
        self.rank     = rank

        self.hosp_U   = nn.Embedding(num_hospitals, med_size * rank)
        self.hosp_V   = nn.Linear(emb_dim, rank, bias=False)

        self.long_proj = nn.Sequential(
            nn.Linear(NUM_LONG_FEATS, emb_dim),      # C1
            nn.GELU(),
            nn.Linear(emb_dim, rank),
        )

        self.long_gate = nn.Sequential(
            nn.Linear(emb_dim + NUM_LONG_FEATS, med_size),   # C1
            nn.Sigmoid(),
        )

        self.hosp_gate = nn.Linear(emb_dim * 2, med_size)

        self.hosp_scale = nn.Parameter(torch.tensor(0.1))

        self.hosp_bias  = nn.Embedding(num_hospitals, med_size)

        self.hosp_freq_bias = nn.Embedding(num_hospitals, med_size)
        nn.init.zeros_(self.hosp_freq_bias.weight)

        self.dropout = nn.Dropout(dropout)

    def initialize_freq_bias(self, hosp_drug_freq_matrix):
        """
        hosp_drug_freq_matrix : [num_hospitals, med_size]
                                log-normalized drug frequency per hospital
        """
        with torch.no_grad():
            self.hosp_freq_bias.weight.copy_(
                torch.FloatTensor(hosp_drug_freq_matrix)
            )

    def forward(
        self,
        patient_emb,          # [B, d]
        hosp_ids,             # [B]
        hosp_emb,             # [B, d]
        is_recurring,         # [B]
        is_new_this_visit,    # [B]
        visit_depth,          # [B]
        history_richness,     # [B]
        med_long=None,        # [B, NUM_MED_LONG_FEATS]  medication scalars (C1); zeros if None
    ):
        """
        Returns enriched hospital residual logits [B, M]
        """
        B = patient_emb.size(0)
        M = self.med_size
        R = self.rank

        long_feats = torch.stack([
            is_recurring,
            is_new_this_visit,
            visit_depth,
            history_richness,
        ], dim=-1)                                     # [B, 4]
        if med_long is None:
            med_long = torch.zeros(B, NUM_MED_LONG_FEATS, device=long_feats.device,
                                   dtype=long_feats.dtype)
        long_feats = torch.cat([long_feats, med_long], dim=-1)   # [B, NUM_LONG_FEATS]  (C1)

        U   = self.hosp_U(hosp_ids).view(B, M, R)     # [B, M, R]

        V_patient = self.hosp_V(patient_emb)           # [B, R]
        V_long    = self.long_proj(long_feats)         # [B, R]
        V         = (V_patient + V_long).unsqueeze(-1) # [B, R, 1]

        res       = torch.bmm(U, V).squeeze(-1)        # [B, M]

        gate_input = torch.cat([hosp_emb, patient_emb], dim=-1)  # [B, 2d]
        gate       = torch.sigmoid(self.hosp_gate(gate_input))    # [B, M]

        long_gate_input = torch.cat([patient_emb, long_feats], dim=-1)  # [B, d+8]
        long_gate       = self.long_gate(long_gate_input)                # [B, M]

        adapter_out = self.hosp_scale * gate * long_gate * res     # [B, M]
        adapter_out = self.dropout(adapter_out)

        h_bias      = self.hosp_bias(hosp_ids)                     # [B, M]

        freq_bias   = self.hosp_freq_bias(hosp_ids)                # [B, M]

        return adapter_out + h_bias + freq_bias                    # [B, M]


# =============================================================================
# COMPONENT 5b — HOSPITAL-ADAPTIVE COPY PRIOR   (B1)
# =============================================================================

class HospitalCopyPrior(nn.Module):
    """
    Adds a "continue what was given before" logit to every drug:

        copy[b, m] = s_prev[b] * prev_med[b, m]
                   + s_hist[b] * (hist_med[b, m] - prev_med[b, m])

    The two strengths are  s = global scalar + per-hospital term
                             + patient-conditioned gate,
    so each hospital can learn how strongly it repeats the last visit's drugs
    and how strongly it revives older ones. Every term is zero-initialised
    (see reset_zero_init), so the prior starts neutral and is learned.
    """

    def __init__(self, num_hospitals, emb_dim):
        super().__init__()
        self.global_strength = nn.Parameter(torch.zeros(2))      # [prev, hist-not-last]
        self.hosp_strength   = nn.Embedding(num_hospitals, 2)
        self.patient_gate    = nn.Linear(emb_dim, 2)
        self.reset_zero_init()

    def reset_zero_init(self):
        """Call again after any blanket re-initialisation (the decoder does)."""
        nn.init.zeros_(self.hosp_strength.weight)
        nn.init.zeros_(self.patient_gate.weight)
        nn.init.zeros_(self.patient_gate.bias)

    def forward(self, patient_emb, hosp_ids, prev_med, hist_med):
        """
        patient_emb : [B, d]
        hosp_ids    : [B]
        prev_med    : [B, M]  last past visit multi-hot
        hist_med    : [B, M]  any earlier visit multi-hot
        Returns     : [B, M]  additive logit
        """
        s = (self.global_strength.unsqueeze(0)
             + self.hosp_strength(hosp_ids)
             + self.patient_gate(patient_emb))                    # [B, 2]
        older = (hist_med - prev_med).clamp(min=0.0)              # given earlier, but not last visit
        return s[:, 0:1] * prev_med + s[:, 1:2] * older           # [B, M]


# =============================================================================
# COMPONENT 6 — GLOBAL DRUG FREQUENCY BIAS   (unchanged)
# =============================================================================

class GlobalDrugFrequencyBias(nn.Module):
    """
    Learnable global drug frequency bias, initialized from corpus-wide
    drug prescription frequencies.
    """

    def __init__(self, med_size):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(med_size))

    def initialize_from_freq(self, drug_freq_vector):
        with torch.no_grad():
            self.bias.copy_(torch.FloatTensor(drug_freq_vector))

    def forward(self, B, device):
        """Returns [B, med_size] bias broadcast to batch."""
        return self.bias.unsqueeze(0).expand(B, -1)


# =============================================================================
# MAIN DECODER — MODIFIED UNIFIED HOSPITAL DECODER  (v7)
# =============================================================================

class ModifiedUnifiedHospitalDecoder(nn.Module):
    """
    Modified Hospital-Adaptive Decoder — v7 (v6 medication-aware decoder +
    node-level cross-attention; see the module docstring).
    """

    def __init__(
        self,
        emb_dim,
        med_size,
        num_hospitals,
        num_transformer_heads  = 4,
        num_transformer_layers = 2,
        num_experts            = 4,
        adapter_rank           = None,
        dropout                = 0.1,
        cross_node_types       = DEFAULT_CROSS_NODE_TYPES,   # v7
    ):
        super().__init__()

        self.emb_dim      = emb_dim
        self.med_size     = med_size
        self.num_hospitals= num_hospitals

        # v7: which node types form the cross-attention memory. Key-type id of
        # cross_node_types[i] is i + 1; id 0 is the patient token.
        self.cross_node_types = tuple(cross_node_types)
        if len(self.cross_node_types) == 0:
            raise ValueError("cross_node_types must not be empty")
        self.num_key_types    = 1 + len(self.cross_node_types)

        # v7: inspection switch (see module docstring)
        self.store_cross_attn = False
        self.last_cross_attn  = None
        self.last_key_types   = None
        self.last_key_pad     = None

        # ---- D1: Global Drug Token table, [M + 1, d] ----
        # Row 0 = padding (kept at zero), row i + 1 = medication i. Same layout
        # as the encoder's `med_embed`, so the two can share it
        # (see tie_to_encoder). `drug_tokens` below is a property = rows 1..M.
        med_table = torch.randn(med_size + 1, emb_dim) * 0.02
        med_table[0].zero_()
        self.med_table    = nn.Parameter(med_table)

        # ---- PRESERVED: Patient-Conditioned Token Mixer ----
        self.token_mixer  = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.GELU(),
            nn.Linear(emb_dim, emb_dim),
        )

        # ---- PRESERVED: Hospital Embedding ----
        self.hosp_emb     = nn.Embedding(num_hospitals, emb_dim)

        # ---- PRESERVED: Pre-Norm FiLM on Patient Embedding ----
        self.film_gamma   = nn.Linear(emb_dim, emb_dim)
        self.film_beta    = nn.Linear(emb_dim, emb_dim)
        self.patient_norm = nn.LayerNorm(emb_dim)

        # ---- Hospital Formulary Embedding (drug token FiLM + formulary shift) ----
        self.formulary_emb = HospitalFormularyEmbedding(
            num_hospitals = num_hospitals,
            emb_dim       = emb_dim,
            med_size      = med_size,
        )

        # ---- Drug Co-Prescription Attention Bias ----
        self.copres_bias_module = DrugCoPrescriptionBias(
            med_size  = med_size,
            num_heads = num_transformer_heads,
        )

        # ---- v7: projection of encoder node embeddings into the key space ----
        self.node_proj    = nn.Linear(emb_dim, emb_dim)
        self.node_norm    = nn.LayerNorm(emb_dim)
        # one embedding per NODE type (id t_idx -> row t_idx - 1). The patient token
        # is always slot 0 and gets none, so the node_out=None fallback is exactly v6.
        self.key_type_emb = nn.Embedding(len(self.cross_node_types), emb_dim)

        # ---- Enhanced Drug Graph Transformer ----
        self.transformer  = EnhancedDrugGraphTransformer(
            dim           = emb_dim,
            heads         = num_transformer_heads,
            layers        = num_transformer_layers,
            dropout       = dropout,
            med_size      = med_size,
            num_hospitals = num_hospitals,
            num_key_types = self.num_key_types,
        )

        # ---- PRESERVED: Drug Norm ----
        self.drug_norm    = nn.LayerNorm(emb_dim)

        # ---- PRESERVED: Patient Residual ----
        self.patient_residual = nn.Linear(emb_dim, med_size)

        # ---- Longitudinal-Aware Dual MoE Scorer ----
        self.dual_scorer  = LongitudinalDualScorer(
            emb_dim     = emb_dim,
            med_size    = med_size,
            num_experts = num_experts,
            dropout     = dropout,
        )

        # ---- Enriched Low-Rank Hospital Adapter ----
        self.hosp_adapter = EnrichedHospitalAdapter(
            num_hospitals = num_hospitals,
            emb_dim       = emb_dim,
            med_size      = med_size,
            rank          = adapter_rank,
            dropout       = dropout,
        )

        # ---- Global Drug Frequency Bias ----
        self.global_freq_bias = GlobalDrugFrequencyBias(med_size)

        # ---- B1: hospital-adaptive copy prior ----
        self.copy_prior = HospitalCopyPrior(num_hospitals, emb_dim)

        # ---- B2: per-drug history features -> drug-token enrichment ----
        self.hist_proj = nn.Linear(NUM_HIST_FEATS, emb_dim)

        # ---- B3: graph-contextual med embeddings from the encoder ----
        self.med_ctx_proj = nn.Linear(emb_dim, emb_dim)
        self.med_ctx_norm = nn.LayerNorm(emb_dim)
        self.med_ctx_gate = nn.Linear(emb_dim * 2, emb_dim)
        self.med_absent   = nn.Parameter(torch.randn(emb_dim) * 0.02)   # token for drugs with no med node

        # ---- PRESERVED: Temperature Scaling ----
        self.temp = nn.Parameter(torch.tensor(1.0))

        # ---- Co-prescription matrix buffer ----
        self.register_buffer(
            'copres_matrix',
            torch.zeros(med_size, med_size)
        )

        self._init_weights()

        # Re-apply hosp_freq_bias's intentional zero-init AFTER generic
        # init (FIX 3, carried over), so it can never be silently
        # clobbered by _init_weights()'s blanket `normal_` over every
        # nn.Embedding.
        nn.init.zeros_(self.hosp_adapter.hosp_freq_bias.weight)
        # Same for the copy prior's zero-inits (B1).
        self.copy_prior.reset_zero_init()
        # v7: hospital cross-attention bias starts neutral (zero), and the key-type
        # embeddings get a scale comparable to the LayerNorm'd keys.
        for layer in self.transformer.layers:
            nn.init.zeros_(layer["hosp_cross_bias"].weight)
        nn.init.normal_(self.key_type_emb.weight, mean=0.0, std=0.1)   # (rows = node types)

    @property
    def drug_tokens(self):
        """[M, d] drug token matrix = rows 1..M of med_table (D1)."""
        return self.med_table[1:]

    def tie_to_encoder(self, encoder):
        """
        D1: share this decoder's drug-token table with the encoder's medication
        embedding. Call ONCE, BEFORE creating the optimizer. The shared tensor
        is then a single parameter; build the optimizer from a de-duplicated
        parameter list (see the usage example), otherwise PyTorch complains
        that a parameter appears in more than one group.
        """
        encoder.tie_med_embedding(self.med_table)

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0, std=0.02)

    # ------------------------------------------------------------------
    # INITIALIZATION HELPERS (call once before training)
    # ------------------------------------------------------------------

    def initialize_copres_matrix(self, co_matrix):
        with torch.no_grad():
            self.copres_matrix.copy_(torch.FloatTensor(co_matrix))

    def initialize_global_freq_bias(self, drug_freq_vector):
        self.global_freq_bias.initialize_from_freq(drug_freq_vector)

    def initialize_hospital_freq_bias(self, hosp_drug_freq_matrix):
        self.hosp_adapter.initialize_freq_bias(hosp_drug_freq_matrix)

    # ------------------------------------------------------------------
    # FIX 5 — LONGITUDINAL FEATURE EXTRACTION FROM THE HETEROGRAPH
    # ------------------------------------------------------------------

    def extract_longitudinal_features(self, g):
        """
        Aggregates node-level longitudinal features to graph level, reading
        directly from the batched heterograph (dgl.sum_nodes / dgl.mean_nodes
        per node type, no per-graph Python loop).

          g_recurring / g_new / g_richness : DIAG + PROC nodes COMBINED
          g_depth ("visit_depth")          : VISIT nodes (same constant on
                                              every visit node of a graph)

        Returns graph-level scalars [B] each:
          is_recurring_mean, is_new_mean, visit_depth, history_richness
        """
        diag_counts = g.batch_num_nodes('diag').float()    # [B]
        proc_counts = g.batch_num_nodes('proc').float()    # [B]
        combined_counts = (diag_counts + proc_counts).clamp(min=1.0)

        diag_rec_sum = dgl.sum_nodes(g, 'is_recurring', ntype='diag')   # [B]
        proc_rec_sum = dgl.sum_nodes(g, 'is_recurring', ntype='proc')   # [B]
        diag_new_sum = dgl.sum_nodes(g, 'is_new', ntype='diag')         # [B]
        proc_new_sum = dgl.sum_nodes(g, 'is_new', ntype='proc')         # [B]

        g_recurring = (diag_rec_sum + proc_rec_sum) / combined_counts
        g_new       = (diag_new_sum + proc_new_sum) / combined_counts

        # history_richness: fraction of diag+proc nodes with is_recurring > 0.3
        g.nodes['diag'].data['_rec_hi'] = (g.nodes['diag'].data['is_recurring'] > 0.3).float()
        g.nodes['proc'].data['_rec_hi'] = (g.nodes['proc'].data['is_recurring'] > 0.3).float()
        diag_hi_sum = dgl.sum_nodes(g, '_rec_hi', ntype='diag')
        proc_hi_sum = dgl.sum_nodes(g, '_rec_hi', ntype='proc')
        g_richness  = (diag_hi_sum + proc_hi_sum) / combined_counts
        del g.nodes['diag'].data['_rec_hi']
        del g.nodes['proc'].data['_rec_hi']

        # visit_depth: mean visit_count over visit nodes
        g_depth = dgl.mean_nodes(g, 'visit_count', ntype='visit')       # [B]

        return g_recurring, g_new, g_depth, g_richness

    # ------------------------------------------------------------------
    # v6 — MEDICATION HISTORY FROM THE HETEROGRAPH  (A1, A2, A3, C1, E2)
    # ------------------------------------------------------------------

    def _real_med_nodes(self, g):
        """
        Returns (gi, ids, real, nm): per med node its graph index in the batch,
        its medication id (token_primary - 1), a mask of REAL med nodes (the
        inert dummy node has token_primary == 0), and the node data dict.
        All med nodes were built from PAST visits only by the dataset.
        """
        nm = g.nodes['med'].data
        counts = g.batch_num_nodes('med')
        gi = torch.repeat_interleave(torch.arange(counts.size(0), device=counts.device), counts)
        tok = nm['token_primary'].long()
        ids = tok - 1
        real = (tok > 0) & (ids < self.med_size)
        return gi, ids, real, nm

    def compute_prior_drug_mask(self, g):
        """
        E2: prior_drug_mask [B, M] = 1 if the drug was given in ANY earlier
        visit (= hist_med, A2). Use this as `prior_drug_mask` for
        DualScorerAuxLoss -- it is leak-free by construction.
        """
        gi, ids, real, _ = self._real_med_nodes(g)
        B = g.batch_num_nodes('med').size(0)
        hist = torch.zeros(B, self.med_size, device=gi.device)
        hist[gi[real], ids[real]] = 1.0
        return hist

    def extract_medication_features(self, g, prev_med=None):
        """
        Returns a dict:
          'prev_med'  [B, M]    A1  last past visit (dataset's prev_med if
                                    given, else derived from `in_last_visit`)
          'hist_med'  [B, M]    A2  any earlier visit
          'hist_feats'[B, M, 5] A3  [in_last_visit, any_prior, freq,
                                     log1p(visits_since_last), idf]; 0 if never given
          'med_long'  [B, 4]    C1  [log1p(#past meds), frac recurring,
                                     frac in last visit, log1p(#meds in last visit)]
        Everything is zero for patients without earlier medications.
        """
        gi, ids, real, nm = self._real_med_nodes(g)
        B = g.batch_num_nodes('med').size(0)
        M = self.med_size
        device = gi.device
        gi_r, ids_r = gi[real], ids[real]

        hist_med = torch.zeros(B, M, device=device)
        hist_med[gi_r, ids_r] = 1.0

        in_last = nm['in_last_visit'][real].float()
        if prev_med is None:
            prev = torch.zeros(B, M, device=device)
            prev[gi_r, ids_r] = in_last
        else:
            prev = prev_med.to(device).float()

        node_feats = torch.stack([
            nm['freq'][real].float(),                              # log1p(decayed count) (set by dataset)
            torch.log1p(nm['visits_since_last'][real].float().clamp(min=0.0)),
            nm['idf'][real].float(),
        ], dim=-1)                                                 # [N_real, 3]
        hist_feats = torch.zeros(B, M, NUM_HIST_FEATS, device=device)
        hist_feats[..., 0] = prev
        hist_feats[..., 1] = hist_med
        hist_feats[gi_r, ids_r, 2:5] = node_feats

        n_real = torch.zeros(B, device=device).index_add_(0, gi_r, torch.ones_like(in_last))
        n_rec  = torch.zeros(B, device=device).index_add_(0, gi_r, nm['is_recurring'][real].float())
        n_last = torch.zeros(B, device=device).index_add_(0, gi_r, in_last)
        denom = n_real.clamp(min=1.0)
        med_long = torch.stack([
            torch.log1p(n_real),
            n_rec / denom,
            n_last / denom,
            torch.log1p(n_last),
        ], dim=-1)                                                 # [B, NUM_MED_LONG_FEATS]

        return {'prev_med': prev, 'hist_med': hist_med,
                'hist_feats': hist_feats, 'med_long': med_long}

    def _med_context(self, B, med_out):
        """
        B3: scatter the encoder's final med-node embeddings into [B, M, d]
        (learned `med_absent` token for drugs without a med node).
        """
        M = self.med_size
        h_med = med_out['h_med']
        ids = med_out['med_ids']
        gi = med_out['graph_idx']
        ok = med_out['valid'] & (ids < M)
        vals = self.med_ctx_norm(self.med_ctx_proj(h_med[ok]))           # [N_ok, d]
        ctx = self.med_absent.view(1, 1, -1).expand(B, M, -1).contiguous()
        return ctx.index_put((gi[ok], ids[ok]), vals)                    # [B, M, d]

    # ------------------------------------------------------------------
    # v7 — CROSS-ATTENTION MEMORY: [patient | diag | proc | visit] per graph
    # ------------------------------------------------------------------

    def _build_memory(self, g, node_out, patient_emb):
        """
        Builds the padded cross-attention memory.

        Slot 0 of every row is the patient token (always valid, so the softmax
        never sees a fully masked row). Slots 1.. hold the graph's nodes grouped
        by node type in `cross_node_types` order, node order preserved inside a
        type, followed by padding. Nodes flagged `is_pad` by the dataset (inert
        placeholders for "no diagnoses / procedures") stay in their slot but are
        masked exactly like padding.

        Returns
          memory    [B, Nk, d]  Nk = 1 + max_b(#nodes_b)
          key_types [B, Nk]     long, 0 = patient, i + 1 = cross_node_types[i]
          key_pad   [B, Nk]     bool, True = padding
        """
        B, d = patient_emb.shape
        device = patient_emb.device

        patient_key = patient_emb                                        # [B, d] (no type emb: slot 0)

        hs, gis, tids, pads = [], [], [], []
        if node_out is not None:
            for t_idx, nt in enumerate(self.cross_node_types, start=1):
                if nt not in node_out:
                    continue
                h = node_out[nt]
                if h.dim() != 2 or h.size(1) != d or h.size(0) != g.num_nodes(nt):
                    raise ValueError(
                        f"node_out['{nt}'] must be [{g.num_nodes(nt)}, {d}], got {tuple(h.shape)}")
                counts = g.batch_num_nodes(nt).to(device)
                if counts.size(0) != B:
                    raise ValueError(f"graph batch size {counts.size(0)} != patient_emb batch {B}")
                gis.append(torch.repeat_interleave(torch.arange(B, device=device), counts))
                tids.append(torch.full((h.size(0),), t_idx, dtype=torch.long, device=device))
                # I1: inert placeholder nodes (patient has no diag / proc ...) are
                # flagged `is_pad` by the dataset and must not act as attention keys.
                # Absent flag (older dataset) -> every node is real.
                nd = g.nodes[nt].data
                if 'is_pad' in nd:
                    pads.append(nd['is_pad'].to(device) > 0.5)
                else:
                    pads.append(torch.zeros(h.size(0), dtype=torch.bool, device=device))
                hs.append(h)

        if len(hs) == 0:                       # no node memory -> only the patient token
            memory    = patient_key.unsqueeze(1)
            key_types = torch.zeros(B, 1, dtype=torch.long, device=device)
            key_pad   = torch.zeros(B, 1, dtype=torch.bool, device=device)
            return memory, key_types, key_pad

        h_all   = torch.cat(hs, dim=0)                                   # [N, d]
        gi_all  = torch.cat(gis, dim=0)                                  # [N]
        tid_all = torch.cat(tids, dim=0)                                 # [N]
        dum_all = torch.cat(pads, dim=0)                                 # [N] bool, I1 placeholders

        h_all = self.node_norm(self.node_proj(h_all)) + self.key_type_emb(tid_all - 1)

        # group by graph (stable: keeps type order, then node order)
        order   = torch.argsort(gi_all, stable=True)
        h_all   = h_all[order]
        gi_s    = gi_all[order]
        tid_s   = tid_all[order]
        dum_s   = dum_all[order]

        n_per   = torch.bincount(gi_s, minlength=B)                      # [B]
        starts  = torch.cumsum(n_per, dim=0) - n_per                     # [B]
        pos     = torch.arange(gi_s.numel(), device=device) - starts[gi_s]
        n_max   = int(n_per.max().item()) if gi_s.numel() > 0 else 0

        nodes = h_all.new_zeros(B, n_max, d).index_put((gi_s, pos), h_all)
        types = tid_s.new_zeros(B, n_max).index_put((gi_s, pos), tid_s)
        pad   = torch.arange(n_max, device=device).unsqueeze(0) >= n_per.unsqueeze(1)   # [B, n_max]
        dummy = torch.zeros(B, n_max, dtype=torch.bool, device=device).index_put((gi_s, pos), dum_s)
        pad   = pad | dummy                                              # padding OR placeholder node

        memory    = torch.cat([patient_key.unsqueeze(1), nodes], dim=1)
        key_types = torch.cat([torch.zeros(B, 1, dtype=torch.long, device=device), types], dim=1)
        key_pad   = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=device), pad], dim=1)
        return memory, key_types, key_pad

    # ------------------------------------------------------------------
    # FORWARD PASS
    # ------------------------------------------------------------------

    def forward(
        self,
        patient_emb,          # [B, d]     from encoder (HMTEEncoder's h_patient)
        hosp_ids,             # [B]        integer hospital ids (convert the dataset's
                              #            `hids` list[str] via vocab['hospital'])
        g,                    # batched dgl.heterograph (same g passed to the encoder)
        prev_med=None,        # [B, M]     G1: dataset's E1 prev_med (optional; derived
                              #            from g if None)
        med_out=None,         # dict       G1: encoder(g, return_med_nodes=True)[1]
                              #            (optional; B3 is skipped if None)
        node_out=None,        # dict       v7: ntype -> [N_ntype, d] final encoder node
                              #            embeddings (optional; None -> single patient
                              #            token, i.e. v6 behaviour)
    ):
        """
        Forward pass through the hospital-adaptive decoder.

        Returns:
          probs           : [B, M]  sigmoid probabilities
          logits          : [B, M]  raw logits (for loss computation)
          chronic_logits  : [B, M]  chronic scorer output (auxiliary)
          acute_logits    : [B, M]  acute scorer output   (auxiliary)
        """
        B, D = patient_emb.shape
        M    = self.med_size

        # ==============================================================
        # STEP 1: Extract graph-level longitudinal features (FIX 5)
        # ==============================================================
        g_recurring, g_new, g_depth, g_richness = \
            self.extract_longitudinal_features(g)

        # v6: medication history (A1, A2, A3, C1) -- past visits only
        med_feats = self.extract_medication_features(g, prev_med)
        prev_med_b = med_feats['prev_med']                 # [B, M]
        hist_med_b = med_feats['hist_med']                 # [B, M]
        med_long   = med_feats['med_long']                 # [B, NUM_MED_LONG_FEATS]

        # ==============================================================
        # STEP 2: Hospital embedding
        # ==============================================================
        h_emb = self.hosp_emb(hosp_ids)                   # [B, d]

        # ==============================================================
        # STEP 3: FiLM on patient embedding (PRESERVED)
        # ==============================================================
        gamma       = self.film_gamma(h_emb)               # [B, d]
        beta        = self.film_beta(h_emb)                # [B, d]
        patient_emb = self.patient_norm(patient_emb)
        patient_emb = patient_emb * (1 + gamma) + beta    # [B, d]

        # ==============================================================
        # STEP 4: Patient-conditioned drug token initialization (PRESERVED)
        # ==============================================================
        base_tokens  = self.drug_tokens.unsqueeze(0).expand(B, -1, -1)  # [B, M, d]
        patient_mix  = self.token_mixer(patient_emb).unsqueeze(1)       # [B, 1, d]
        drug_tokens  = base_tokens + patient_mix                         # [B, M, d]

        # B2: per-drug history features enrich the drug tokens
        drug_tokens  = drug_tokens + self.hist_proj(med_feats['hist_feats'])   # [B, M, d]

        # B3: graph-contextual med embeddings from the encoder (gated)
        if med_out is not None:
            med_ctx    = self._med_context(B, med_out)                   # [B, M, d]
            ctx_gate   = torch.sigmoid(
                self.med_ctx_gate(torch.cat([drug_tokens, med_ctx], dim=-1)))
            drug_tokens = drug_tokens + ctx_gate * med_ctx               # [B, M, d]

        # ==============================================================
        # STEP 5: Hospital formulary conditioning on drug tokens
        # ==============================================================
        drug_tokens  = self.formulary_emb(drug_tokens, hosp_ids)        # [B, M, d]

        # ==============================================================
        # STEP 6: Co-prescription attention bias
        # ==============================================================
        copres_bias  = self.copres_bias_module(self.copres_matrix)      # [1, H, M, M]

        # ==============================================================
        # STEP 7: Enhanced Drug Graph Transformer (v7: node-level cross-attention)
        # ==============================================================
        memory, key_types, key_pad = self._build_memory(g, node_out, patient_emb)   # [B, Nk, d]
        tr_out = self.transformer(
            memory        = memory,
            key_types     = key_types,
            key_pad       = key_pad,
            drug_tokens   = drug_tokens,
            hosp_emb      = h_emb,
            copres_bias   = copres_bias,
            return_attn   = self.store_cross_attn,
        )
        if self.store_cross_attn:
            drug_context, self.last_cross_attn = tr_out
            self.last_key_types = key_types.detach()
            self.last_key_pad   = key_pad.detach()
        else:
            drug_context = tr_out                                        # [B, M, d]

        # ==============================================================
        # STEP 8: Longitudinal-aware dual MoE scoring
        # ==============================================================
        base_logits, chronic_logits, acute_logits = self.dual_scorer(
            drug_context      = drug_context,
            patient_emb       = patient_emb,
            is_recurring      = g_recurring,
            is_new_this_visit = g_new,
            visit_depth       = g_depth,
            history_richness  = g_richness,
            med_long          = med_long,                    # C1
            hist_med          = hist_med_b,                  # B4
        )                                                    # [B,M], [B,M], [B,M]

        # ==============================================================
        # STEP 9: Patient residual (PRESERVED)
        # ==============================================================
        logits = base_logits + self.patient_residual(patient_emb)       # [B, M]

        # ==============================================================
        # STEP 10: Enriched hospital adapter residual
        # ==============================================================
        adapter_out = self.hosp_adapter(
            patient_emb       = patient_emb,
            hosp_ids          = hosp_ids,
            hosp_emb          = h_emb,
            is_recurring      = g_recurring,
            is_new_this_visit = g_new,
            visit_depth       = g_depth,
            history_richness  = g_richness,
            med_long          = med_long,                                # C1
        )                                                                # [B, M]

        logits = logits + adapter_out

        # B1: hospital-adaptive copy prior ("continue earlier medications")
        logits = logits + self.copy_prior(patient_emb, hosp_ids, prev_med_b, hist_med_b)

        # ==============================================================
        # STEP 11: Global drug frequency bias
        # ==============================================================
        logits = logits + self.global_freq_bias(B, logits.device)       # [B, M]

        # ==============================================================
        # STEP 12: Temperature scaling (PRESERVED)
        # ==============================================================
        logits = logits / self.temp.clamp(min=0.1)

        probs  = torch.sigmoid(logits)

        return probs, logits, chronic_logits, acute_logits


# =============================================================================
# AUXILIARY LOSS FOR DUAL SCORER   (unchanged)
# =============================================================================

class DualScorerAuxLoss(nn.Module):
    """
    Auxiliary loss to supervise chronic and acute scorers separately.
    Requires knowing which drugs were in prior visits (prior_drug_mask
    from the data pipeline).
    """

    def __init__(self, weight=0.2):
        super().__init__()
        self.weight = weight
        self.bce    = nn.BCEWithLogitsLoss(reduction='none')

    def forward(
        self,
        chronic_logits,    # [B, M]
        acute_logits,      # [B, M]
        labels,            # [B, M]  ground truth
        prior_drug_mask,   # [B, M]  1 if drug was in a prior visit
    ):
        if prior_drug_mask is None:
            return torch.tensor(0.0, device=chronic_logits.device)

        chronic_mask  = labels * prior_drug_mask              # [B, M]
        acute_mask    = labels * (1 - prior_drug_mask)        # [B, M]

        chronic_loss  = torch.tensor(0.0, device=chronic_logits.device)
        acute_loss    = torch.tensor(0.0, device=acute_logits.device)

        if chronic_mask.sum() > 0:
            per_elem_chronic = self.bce(chronic_logits, chronic_mask)
            chronic_loss = (per_elem_chronic * chronic_mask).sum() / chronic_mask.sum().clamp(min=1)

        if acute_mask.sum() > 0:
            per_elem_acute = self.bce(acute_logits, acute_mask)
            acute_loss = (per_elem_acute * acute_mask).sum() / acute_mask.sum().clamp(min=1)

        return self.weight * (chronic_loss + acute_loss)


# =============================================================================
# PRECOMPUTATION UTILITIES   (unchanged)
# =============================================================================

def build_coprescription_matrix(dataframe, vocab, med_size):
    """
    Precompute normalized drug co-prescription matrix from training corpus.

    co_matrix[i,j] = P(drug_j prescribed | drug_i prescribed)
                   = count(i,j) / count(i)

    Returns: numpy array [med_size, med_size], values in [0,1]
    """
    import numpy as np
    from collections import defaultdict

    co_count  = defaultdict(int)
    marginal  = defaultdict(int)

    for _, row in dataframe.iterrows():
        # F2: same parser as the dataset's label construction
        med_ids = parse_med_ids(row.get('drug_id', []), vocab['med'])
        med_ids = list(set([mid for mid in med_ids if 0 <= mid < med_size]))

        for mid in med_ids:
            marginal[mid] += 1
        for i in range(len(med_ids)):
            for j in range(len(med_ids)):
                if i != j:
                    co_count[(med_ids[i], med_ids[j])] += 1

    matrix = np.zeros((med_size, med_size), dtype=np.float32)
    for (i, j), cnt in co_count.items():
        if marginal[i] > 0:
            matrix[i][j] = cnt / marginal[i]

    return matrix


def build_drug_freq_vector(dataframe, vocab, med_size):
    """
    Precompute log-normalized global drug frequency vector.

    Returns: numpy array [med_size], z-scored log frequency
    """
    import numpy as np

    freq = np.zeros(med_size, dtype=np.float32)
    N    = len(dataframe)

    for _, row in dataframe.iterrows():
        # F1 + F2: dataset parser; medication id 0 is counted.
        for mid in parse_med_ids(row.get('drug_id', []), vocab['med']):
            if 0 <= mid < med_size:
                freq[mid] += 1

    freq      = np.log1p(freq)
    freq_mean = freq.mean()
    freq_std  = freq.std() + 1e-8
    freq      = (freq - freq_mean) / freq_std   # zero-centered

    return freq


def build_hospital_drug_freq_matrix(dataframe, vocab, med_size, num_hospitals,
                                     hosp_vocab):
    """
    Precompute per-hospital log-normalized drug frequency matrix.

    Returns: numpy array [num_hospitals, med_size]
    """
    import numpy as np

    matrix = np.zeros((num_hospitals, med_size), dtype=np.float32)

    hosp_counts = np.zeros(num_hospitals, dtype=np.float32)

    for _, row in dataframe.iterrows():
        hid     = str(row.get('hospital_id', ''))
        hid_idx = hosp_vocab.get(hid)
        if hid_idx is None or hid_idx >= num_hospitals:
            continue

        hosp_counts[hid_idx] += 1

        # F1 + F2: dataset parser; medication id 0 is no longer dropped.
        for mid in parse_med_ids(row.get('drug_id', []), vocab['med']):
            if 0 <= mid < med_size:
                matrix[hid_idx][mid] += 1

    for h in range(num_hospitals):
        if hosp_counts[h] > 0:
            matrix[h] = np.log1p(matrix[h]) / (np.log1p(hosp_counts[h]) + 1e-8)

    return matrix


# =============================================================================
# USAGE EXAMPLE
# =============================================================================
"""
from itertools import chain

# ---- Step 1: Precompute corpus statistics ----
copres_matrix        = build_coprescription_matrix(train_df, vocab, MED_SIZE)
drug_freq_vector     = build_drug_freq_vector(train_df, vocab, MED_SIZE)
hosp_drug_freq_mat   = build_hospital_drug_freq_matrix(
                           train_df, vocab, MED_SIZE,
                           num_hospitals, vocab['hospital'])

# ---- Step 2: Initialize decoder ----
decoder = ModifiedUnifiedHospitalDecoder(
    emb_dim                = 256,   # MUST match the encoder's d_model
    med_size               = MED_SIZE,
    num_hospitals          = num_hospitals,
    num_transformer_heads  = 4,
    num_transformer_layers = 2,
    num_experts            = 4,
    adapter_rank           = None,   # defaults to emb_dim // 8
    dropout                = 0.1,
    cross_node_types       = ('diag', 'proc', 'visit'),   # v7
).to(device)

decoder.initialize_copres_matrix(copres_matrix)
decoder.initialize_global_freq_bias(drug_freq_vector)
decoder.initialize_hospital_freq_bias(hosp_drug_freq_mat)

# D1: share the drug-token table with the encoder's med embedding
# (AFTER both models are on the device, BEFORE the optimizer).
decoder.tie_to_encoder(encoder)

params = list({id(p): p for p in chain(encoder.parameters(), decoder.parameters())}.values())
optimizer = torch.optim.AdamW(params, lr=1e-3)

dual_aux_loss = DualScorerAuxLoss(weight=0.2)

for batch in train_loader:
    g, labels, prev_meds, hids, indices = batch
    g = g.to(device)
    labels = labels.to(device)
    prev_meds = prev_meds.to(device)

    hosp_ids = torch.tensor(
        [vocab['hospital'][h] for h in hids], dtype=torch.long, device=device
    )

    # Encoder v6.1 (patient_graph_encoder_v6.py). The InfoMax loss and the
    # hospital_ids / training arguments no longer exist. Returns, in order:
    #   h_patient, med_out (if return_med_nodes), node_out (if return_node_embeddings)
    # node_out = {ntype: [g.num_nodes(ntype), d]}: final per-node embeddings,
    # row-aligned with g.nodes[ntype]; the decoder uses its `cross_node_types`.
    h_patient, med_out, node_out = encoder(
        g, return_med_nodes=True, return_node_embeddings=True)

    probs, logits, chronic_logits, acute_logits = decoder(
        patient_emb = h_patient,
        hosp_ids    = hosp_ids,
        g           = g,
        prev_med    = prev_meds,
        med_out     = med_out,
        node_out    = node_out,     # v7 (optional; None -> v6 single-token behaviour)
    )

    prior_drug_mask = decoder.compute_prior_drug_mask(g)

    bce_loss  = F.binary_cross_entropy_with_logits(logits, labels)
    aux_loss  = dual_aux_loss(chronic_logits, acute_logits, labels, prior_drug_mask)
    total_loss = bce_loss + aux_loss          # (InfoMax was removed from the encoder)
"""
############ Longitudinal Hospital-Adaptive Decoder (v7 — node-level cross-attention)
######################################################################
######################################################################

######################################################################
######################################################################
############ New Longitudinal based MedRecommenderPerHosp logic — v5.1 (medication-aware + node-level cross-attention)
############ (InfoMax contrastive loss REMOVED)

"""
=============================================================================
MODIFIED MedRecommenderPerHosp  (v5 = v4 + MEDICATION INFORMATION)
=============================================================================

CHANGE (InfoMax removal)
  * Constructor: `infomax_weight` / `infomax_temperature` removed (also no
    longer passed to the encoder).
  * forward(g, hosp_ids, prev_med=None): the `training` argument is removed
    (it only gated the InfoMax loss; dropout follows model.train()/eval()).
  * forward() now returns a 4-TUPLE
        (probs, logits, chronic_logits, acute_logits)
    -- the trailing `infomax_loss` is gone.
  * Hospital string ids are no longer needed by the encoder (they were used
    only for InfoMax's same-hospital grouping), so only the integer ids for
    the decoder are built.
  * The encoder is now called as encoder(g) / encoder(g, return_med_nodes=True),
    returning h_patient / (h_patient, med_out).

NEW IN v5.1 — NODE-LEVEL CROSS-ATTENTION IN THE DECODER (decoder v7, encoder v6.1)
  * The decoder's drug tokens now cross-attend over the patient's diag / proc /
    visit NODE embeddings instead of a single pooled patient vector. The encoder
    (v6.1) returns them via forward(g, return_node_embeddings=True) as `node_out`;
    this wrapper requests them and passes them on to the decoder.
  * `use_node_attention=True` (constructor): set False for the clean ablation
    "decoder WITHOUT node-level cross-attention" (= the v6 single-patient-token
    behaviour, numerically identical to the previous decoder). Independent of
    `use_med_nodes`.
  * `cross_node_types=('diag', 'proc', 'visit')` (constructor): which node types
    form the cross-attention memory (passed to the decoder).
  * forward() signature and 4-tuple return are UNCHANGED.
  * Nothing else changed: hospital ids, tying, corpus statistics, prior_drug_mask.

NEW IN v5 (approved: MRH-R1, R2, R3, A, B1, C, D1) -- matches
patient_graph_construction_v5.py (dataset), patient_graph_encoder_v6.py
(encoder) and decoder_v7.py (decoder):

MRH-R1  The encoder's `med_vocab_size` is MED_SIZE + 1 (row = med id + 1,
        row 0 = padding). This wrapper's own `med_vocab_size` argument keeps
        meaning MED_SIZE (it is also the decoder's `med_size`), so the wrapper
        passes `med_vocab_size + 1` to the encoder. Call sites are unchanged.
MRH-R2  forward(g, hosp_ids, prev_med=None):
          * `prev_med` is the dataset's E1 `prev_meds` (collate_batch's 3rd
            element). Optional: if omitted the decoder derives it from `g`.
          * the encoder is called with return_med_nodes=True and its `med_out`
            is passed to the decoder together with `prev_med` (decoder B3 / G1).
MRH-R3  Docstrings, import comments and the usage example updated (5-tuple
        loader output, prior_drug_mask).
MRH-A   `tie_med_embeddings=True` (constructor): the decoder's drug-token
        table is shared with the encoder's medication embedding
        (decoder.tie_to_encoder(encoder)). The shared tensor is ONE parameter,
        registered under the encoder (`encoder.node_init.med_embed.weight`);
        `model.parameters()` lists it once, so no manual de-duplication is
        needed. NOTE for the training strategy: freezing the encoder also
        freezes the decoder's drug-token table.
MRH-B1  `model.compute_prior_drug_mask(g)` -> [B, M] "given in any earlier
        visit", for DualScorerAuxLoss (delegates to the decoder; forward's
        return signature is not changed).
MRH-C   `use_med_nodes=True` (constructor): set False to run the decoder
        WITHOUT the encoder's med-node embeddings (decoder B3 off), for clean
        ablations. The other medication inputs (prev_med / hist features /
        copy prior ...) stay on.
MRH-D1  At construction a warning is emitted if the smallest id in
        vocab['hospital'] is < 1: id 0 is the padding row of the encoder's
        hospital embedding (padding_idx=0) and the dataset's "unknown
        hospital" fallback, so a hospital with id 0 would get an untrained,
        all-zero hospital token. Build vocab['hospital'] 1-based to fix it.

(v4 notes below are retained)
=============================================================================

CHANGES FROM v3, TO MATCH patient_graph_v4.py (dataset) /
patient_graph_encoder_v5.py (encoder) / patient_hospital_decoder_v5.py
(decoder):

FIX 4 — Constructor updated for the heterogeneous encoder.
  `HMTEEncoder.__init__` (v5) requires a NEW parameter,
  `diag_cat_vocab_size` (for the new 'diag_cat' ontology node type), and
  no longer accepts `num_edge_types` AT ALL -- a dgl.heterograph has no
  single "edge type count" scalar (relations are a dict key, not an
  integer id), so the old `num_edge_types=10` call-site argument would
  now raise a TypeError the moment the model is instantiated. This
  wrapper's `__init__` now takes `diag_cat_vocab_size` as a required
  constructor argument (mirroring `diag_code_vocab_size` /
  `proc_vocab_size`) and no longer passes `num_edge_types` to the
  encoder. Also added `time2vec_dim` (default 8) as a pass-through
  constructor argument -- it MUST match whatever
  `PatientGraphDataset(time2vec_dim=...)` was built with, since it sizes
  the encoder's Time2Vec projection layer.

FIX 5 — forward() signature collapsed to match the heterograph pipeline.
  patient_graph_v4.py's `collate_batch` now returns just
  `(batched_graph, labels, hids, indices)` -- NOT the ~18 separate flat
  node-feature tensors (`node_types`, `node_freq`, `is_recurring`,
  `visits_since_first`, `is_leaf_feat`, etc.) that v3's dataset produced.
  Every one of those tensors this wrapper's old `forward()` accepted and
  threaded through to the encoder no longer exists anywhere in the
  pipeline -- node features now live on `g.nodes[ntype].data[...]` per
  node type, and both `HMTEEncoder.forward` (v5) and
  `ModifiedUnifiedHospitalDecoder.forward` (v5) read them straight off
  `g` instead of accepting them as arguments.

FIX 6 — Decoder call no longer passes node_types / is_recurring /
is_new_this_visit / visit_count_feat / graph_sizes.
  `ModifiedUnifiedHospitalDecoder.forward` (v5) is `(patient_emb,
  hosp_ids, g)` -- it computes its own longitudinal aggregation
  internally via `extract_longitudinal_features(g)`, reading directly
  from the heterograph. This wrapper now just passes `g` through
  (the SAME graph object already passed to the encoder) instead of
  pre-extracting and forwarding five tensors the decoder no longer asks
  for.

Everything else is unchanged in spirit from v3: the hospital-id mapping
fix (`hosp2idx` IS `vocab['hospital']`, not a re-derived mapping), and
the corpus-statistics initialization flow.

NOTE ON PHASE 1 / PHASE 2 PARAMETER SPLIT: unchanged -- this class still
exposes no mechanism for separating "global backbone" parameters from
"hospital-specific" parameters; that split belongs in the training
strategy file. Nothing in this file assumes or enforces a particular
freezing scheme.
=============================================================================
"""

import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

# Import from our new modules
# (these files must be in the same directory or on the Python path)
#from patient_graph_encoder_v6 import HMTEEncoder
#from decoder_v7 import (
#    ModifiedUnifiedHospitalDecoder,
#    DualScorerAuxLoss,
#    build_coprescription_matrix,
#    build_drug_freq_vector,
#    build_hospital_drug_freq_matrix,
#)


# =============================================================================
# MODIFIED MedRecommenderPerHosp — v5
# =============================================================================

class MedRecommenderPerHosp(nn.Module):
    """
    Modified multi-center medication recommendation model — v5 (medication-aware).

    Architecture:
      Encoder : HMTEEncoder (v6.1; also returns per-node embeddings for the decoder)
                heterogeneous graph encoder over 6 node types
                (diag, diag_cat, proc, med, visit, hospital) and 47
                canonical relations, per-relation attention modulated by
                the dataset's own normalized edge weights, bidirectional
                ontology propagation over BOTH proc and diag hierarchies,
                uncapped sinusoidal temporal encoding, Time2Vec node
                features, 9-stream pooling readout (incl. two medication
                streams).
                Output: h_patient [B, d_model]  (+ med_out when
                return_med_nodes=True)

      Decoder : ModifiedUnifiedHospitalDecoder (v7)
                Hospital-adaptive decoder with:
                  - Co-prescription graph attention bias
                  - Hospital formulary conditioning (formulary_emb wired in)
                  - Node-level cross-attention: drug tokens attend over the
                    patient's diag/proc/visit node embeddings, with a
                    hospital- and node-type-specific attention bias
                  - Longitudinal-aware dual MoE scorer (8 longitudinal
                    scalars: 4 diag/proc/visit + 4 medication; per-drug
                    history gate bias)
                  - Enriched low-rank hospital adapter
                  - Hospital-adaptive copy prior ("continue earlier meds")
                  - Per-drug history features + graph-contextual med
                    embeddings fused into the drug tokens
                  - Global + hospital drug frequency priors
                  - Drug-token table shared with the encoder (optional)
                Output: probs, logits, chronic_logits, acute_logits

    Parameters
    ----------
    diag_code_vocab_size   : int   size of vocab['diag_code']
    diag_cat_vocab_size    : int   size of vocab['diag_cat'] (NEW, FIX 4 --
                              required by the v5 encoder's diag ontology
                              node type)
    proc_vocab_size         : int   size of vocab['proc_text']
    med_vocab_size          : int   MED_SIZE (number of medications, 0-based
                              ids 0..MED_SIZE-1). NOTE: the encoder is given
                              MED_SIZE + 1 (MRH-R1).
    hospital_vocab          : dict  str -> int, THE SAME vocab['hospital']
                              dict the dataset used to build graphs. Do
                              NOT pass a freshly-derived list/mapping here
                              -- it must be identical to what the dataset
                              read, or encoder/decoder hospital ids will
                              silently disagree.
    d_model                 : int   embedding dimension (default 300)
    num_rgat_layers         : int   heterogeneous R-GAT layers (default 3)
    num_rgat_heads           : int   R-GAT attention heads (default 4)
    num_tree_passes          : int   proc-ontology BiTree-LSTM passes (default 2)
    num_transformer_heads    : int   Transformer heads in encoder (default 4)
    num_transformer_layers   : int   Transformer layers in encoder (default 2)
    num_cross_attn_heads     : int   Hospital cross-attention heads (default 4)
    time2vec_dim              : int   Time2Vec feature width (default 8) --
                              MUST match PatientGraphDataset(time2vec_dim=...)
    num_decoder_heads        : int   Decoder transformer heads (default 4)
    num_decoder_layers       : int   Decoder transformer layers (default 2)
    num_experts               : int   MoE expert count in decoder (default 4)
    adapter_rank               : int   Hospital adapter rank (default d_model//8)
    dropout                    : float Dropout rate (default 0.1)
    tie_med_embeddings         : bool  MRH-A: share the decoder's drug-token
                              table with the encoder's medication embedding
                              (default True)
    use_med_nodes              : bool  MRH-C: pass the encoder's med-node
                              embeddings to the decoder (decoder B3);
                              False = ablation (default True)

    use_node_attention         : bool  v5.1: pass the encoder's per-node embeddings
                              to the decoder for node-level cross-attention;
                              False = ablation (v6 single-patient-token
                              behaviour) (default True)
    cross_node_types           : tuple node types forming the cross-attention memory
                              (default ('diag', 'proc', 'visit'))

    NOTE: `max_visits` and `num_edge_types` are not parameters here (FIX 4)
    -- neither exists in the encoder; passing either would TypeError.
    """

    def __init__(
        self,
        diag_code_vocab_size,
        diag_cat_vocab_size,
        proc_vocab_size,
        med_vocab_size,
        hospital_vocab,
        d_model                = 300,
        num_rgat_layers        = 3,
        num_rgat_heads         = 4,
        num_tree_passes        = 2,
        num_transformer_heads  = 4,
        num_transformer_layers = 2,
        num_cross_attn_heads   = 4,
        time2vec_dim           = 8,
        num_decoder_heads      = 4,
        num_decoder_layers     = 2,
        num_experts            = 4,
        adapter_rank            = None,
        dropout                 = 0.1,
        tie_med_embeddings      = True,    # MRH-A
        use_med_nodes           = True,    # MRH-C
        use_node_attention      = True,    # v5.1
        cross_node_types        = ('diag', 'proc', 'visit'),   # v5.1
    ):
        super().__init__()

        self.d_model    = d_model
        self.med_size   = med_vocab_size
        self.use_med_nodes = bool(use_med_nodes)
        self.use_node_attention = bool(use_node_attention)      # v5.1

        # ------------------------------------------------------------------
        # Hospital ID -> integer index mapping
        # This IS vocab['hospital'] -- the exact same dict the dataset used
        # when building graphs -- not an independently re-derived mapping.
        # ------------------------------------------------------------------
        self.hosp2idx      = {str(k): int(v) for k, v in hospital_vocab.items()}
        # Size embedding tables to cover the largest id actually in use,
        # not just len(hosp2idx), in case ids aren't perfectly contiguous.
        num_hospitals       = (max(self.hosp2idx.values()) + 1) if self.hosp2idx else 1

        # MRH-D1: id 0 is the padding row of the encoder's hospital embedding
        # (padding_idx=0) and the dataset's "unknown hospital" fallback.
        if self.hosp2idx and min(self.hosp2idx.values()) < 1:
            warnings.warn(
                "[MedRecommenderPerHosp] vocab['hospital'] contains id "
                f"{min(self.hosp2idx.values())} (< 1). Id 0 is the padding / unknown row "
                "of the encoder's hospital embedding, so that hospital gets an all-zero, "
                "untrained hospital token in the encoder. Build vocab['hospital'] "
                "1-based (ids 1..H) to avoid this.",
                stacklevel=2,
            )

        # ------------------------------------------------------------------
        # ENCODER: HMTEEncoder (v6)
        # FIX 4: diag_cat_vocab_size and time2vec_dim now required/passed;
        # num_edge_types no longer exists as a parameter, so it is not
        # passed at all.
        # ------------------------------------------------------------------
        self.encoder = HMTEEncoder(
            diag_code_vocab_size   = diag_code_vocab_size,
            diag_cat_vocab_size    = diag_cat_vocab_size,
            proc_vocab_size        = proc_vocab_size,
            hosp_vocab_size        = num_hospitals,
            med_vocab_size         = med_vocab_size + 1,   # MRH-R1: MED_SIZE + 1 (row = id + 1, 0 = pad)
            d_model                = d_model,
            num_rgat_layers        = num_rgat_layers,
            num_rgat_heads         = num_rgat_heads,
            num_tree_passes        = num_tree_passes,
            num_transformer_heads  = num_transformer_heads,
            num_transformer_layers = num_transformer_layers,
            num_cross_attn_heads   = num_cross_attn_heads,
            time2vec_dim           = time2vec_dim,
            dropout                = dropout,
        )

        # ------------------------------------------------------------------
        # DECODER: ModifiedUnifiedHospitalDecoder (v6)
        # ------------------------------------------------------------------
        self.decoder = ModifiedUnifiedHospitalDecoder(
            emb_dim                = d_model,
            med_size               = med_vocab_size,
            num_hospitals          = num_hospitals,
            num_transformer_heads  = num_decoder_heads,
            num_transformer_layers = num_decoder_layers,
            num_experts            = num_experts,
            adapter_rank           = adapter_rank,
            cross_node_types       = cross_node_types,   # v5.1
            dropout                = dropout,
        )

        # ------------------------------------------------------------------
        # MRH-A: share the decoder's drug-token table with the encoder's
        # medication embedding ([MED_SIZE + 1, d_model], row = id + 1). Done
        # here, after both exist and before any optimizer is built. The shared
        # tensor is a single parameter registered under the encoder.
        # ------------------------------------------------------------------
        self.tie_med_embeddings = bool(tie_med_embeddings)
        if self.tie_med_embeddings:
            self.decoder.tie_to_encoder(self.encoder)

    # ------------------------------------------------------------------
    # CORPUS STATISTICS INITIALIZATION
    # Call once after __init__, before training starts
    # (unchanged from v3 -- operates on train_df/vocab directly, never
    # touches graph structure, so nothing here needed to change)
    # ------------------------------------------------------------------

    def initialize_corpus_stats(
        self,
        train_df,
        vocab,
    ):
        """
        Precomputes and injects corpus statistics into the decoder:
          1. Drug co-prescription matrix
          2. Global drug frequency bias
          3. Hospital drug frequency bias

        Must be called ONCE after model creation, before training.
        Uses self.hosp2idx (== vocab['hospital'], passed at construction)
        so the frequency matrix rows line up with the same hospital ids
        the encoder/decoder already use.

        Parameters
        ----------
        train_df : pd.DataFrame   full training dataframe
        vocab    : dict           vocab with 'med' sub-dict (hospital vocab
                                  is taken from self.hosp2idx, which was
                                  set at construction from vocab['hospital']
                                  -- pass the SAME vocab object here for
                                  consistency)
        """
        num_hospitals = (max(self.hosp2idx.values()) + 1) if self.hosp2idx else 1

        print("  [MedRecommenderPerHosp] Building co-prescription matrix...")
        copres_matrix = build_coprescription_matrix(
            train_df, vocab, self.med_size
        )

        print("  [MedRecommenderPerHosp] Building global drug frequency vector...")
        drug_freq_vec = build_drug_freq_vector(
            train_df, vocab, self.med_size
        )

        print("  [MedRecommenderPerHosp] Building hospital drug frequency matrix...")
        hosp_drug_freq = build_hospital_drug_freq_matrix(
            train_df,
            vocab,
            self.med_size,
            num_hospitals,
            self.hosp2idx,     # SAME mapping the encoder/decoder use
        )

        self.decoder.initialize_copres_matrix(copres_matrix)
        self.decoder.initialize_global_freq_bias(drug_freq_vec)
        self.decoder.initialize_hospital_freq_bias(hosp_drug_freq)

        print("  [MedRecommenderPerHosp] Corpus statistics initialized. \u2705")

    # ------------------------------------------------------------------
    # FORWARD PASS   (FIX 5 + FIX 6: collapsed to match the heterograph
    # pipeline -- confirmed against the encoder/decoder's actual current
    # signatures, not assumed)
    # ------------------------------------------------------------------

    def forward(
        self,
        g,                      # batched dgl.heterograph, from
                                 # patient_graph_v4.collate_batch
        hosp_ids,                # list[str]  hospital id strings per graph
                                 # (this is exactly `hids` from
                                 # collate_batch -- NOT yet converted to
                                 # integers; this method does that
                                 # conversion internally, same as v3 did)
        prev_med = None,         # [B, M]      MRH-R2: dataset's E1 `prev_meds`
                                 #             (collate_batch's 3rd element);
                                 #             optional -- derived from g if None
    ):
        """
        Full forward pass: heterograph -> patient embedding -> drug predictions.

        Parameters
        ----------
        g        : batched dgl.heterograph (already moved to the target
                   device by the caller), exactly as returned by
                   patient_graph_construction_v5.collate_batch's first element.
        hosp_ids : list of hospital id strings, one per graph in the batch
                   -- exactly collate_batch's `hids`, fourth element.
                   (An integer tensor is also accepted.)
        prev_med : optional [B, M] multi-hot of the last PAST visit's
                   medications -- collate_batch's `prev_meds`, second-to-last
                   in the 5-tuple's order (g, labels, prev_meds, hids, indices).

        Returns
        -------
        probs           : [B, M]   sigmoid probabilities per drug
        logits          : [B, M]   raw logits (for BCEWithLogitsLoss)
        chronic_logits  : [B, M]   chronic scorer output (auxiliary loss)
        acute_logits    : [B, M]   acute scorer output   (auxiliary loss)
        """
        device = g.device

        # ------------------------------------------------------------------
        # Convert hospital string IDs -> integer index tensor, using the
        # SAME mapping (self.hosp2idx == vocab['hospital']) the dataset
        # used when building each graph's hospital node. The decoder wants
        # the integer ids (for its nn.Embedding lookups).
        # ------------------------------------------------------------------
        if isinstance(hosp_ids, list):
            hosp_int_ids = torch.tensor(
                [self.hosp2idx.get(str(h), 0) for h in hosp_ids],
                dtype  = torch.long,
                device = device,
            )
        else:
            # already an integer tensor
            hosp_int_ids = hosp_ids.to(device)

        # ------------------------------------------------------------------
        # ENCODER FORWARD
        # HMTEEncoder (v6.1): (g, return_med_nodes=False, return_node_embeddings=False)
        #   -> h_patient [B, d_model], then med_out / node_out when requested (in that order)
        # ------------------------------------------------------------------
        # MRH-R2 / MRH-C: with use_med_nodes the encoder also returns `med_out`
        # (final med-node embeddings + ids) for the decoder's B3 fusion.
        # v5.1: with use_node_attention the encoder also returns `node_out`, its final
        # per-node embeddings {ntype: [N_ntype, d_model]}, for the decoder's node-level
        # cross-attention (None -> decoder falls back to the single patient token).
        enc_out = self.encoder(
            g,
            return_med_nodes       = self.use_med_nodes,
            return_node_embeddings = self.use_node_attention,
        )
        med_out, node_out = None, None
        if isinstance(enc_out, tuple):
            h_patient, *extras = enc_out
            extras = iter(extras)
            if self.use_med_nodes:
                med_out = next(extras)
            if self.use_node_attention:
                node_out = next(extras)
        else:
            h_patient = enc_out
        # h_patient : [B, d_model]

        if prev_med is not None:
            prev_med = prev_med.to(device)

        # ------------------------------------------------------------------
        # DECODER FORWARD
        # ModifiedUnifiedHospitalDecoder (v7): (patient_emb, hosp_ids, g,
        # prev_med=None, med_out=None, node_out=None)
        # The decoder computes its own longitudinal feature extraction
        # internally from `g` -- no separate node_types/is_recurring/
        # is_new_this_visit/visit_count_feat/graph_sizes arguments exist
        # anymore, so none are passed here.
        # ------------------------------------------------------------------
        probs, logits, chronic_logits, acute_logits = self.decoder(
            patient_emb = h_patient,
            hosp_ids    = hosp_int_ids,
            g           = g,
            prev_med    = prev_med,     # MRH-R2 (G1)
            med_out     = med_out,      # MRH-R2 / MRH-C (None -> decoder B3 skipped)
            node_out    = node_out,     # v5.1 (None -> single patient token, v6 behaviour)
        )
        # probs          : [B, M]
        # logits         : [B, M]
        # chronic_logits : [B, M]
        # acute_logits   : [B, M]

        return probs, logits, chronic_logits, acute_logits

    # ------------------------------------------------------------------
    # MRH-B1 — prior_drug_mask for DualScorerAuxLoss
    # ------------------------------------------------------------------

    def compute_prior_drug_mask(self, g):
        """
        [B, M] multi-hot: 1 if the drug was given in ANY earlier visit.
        Built from the graph's past-only medication nodes (leak-free), via
        the decoder. Pass it as `prior_drug_mask` to DualScorerAuxLoss.
        forward()'s return signature is not affected.
        """
        return self.decoder.compute_prior_drug_mask(g)


# =============================================================================
# USAGE EXAMPLE
# =============================================================================
"""
# ---- Build vocab (see patient_graph_construction_v5.py) ----
vocab, max_codes_per_diag = build_diag_proc_vocab(train_df, vocab={})
# ... populate vocab['med'] (0-based, 0..MED_SIZE-1) and vocab['hospital']
#     via your existing pipeline. Build vocab['hospital'] 1-BASED (ids 1..H):
#     id 0 is the padding / unknown row of the encoder's hospital embedding
#     (MRH-D1 warns otherwise). ...

# ---- Build model ----
# NOTE: hospital_vocab MUST be the exact same vocab['hospital'] dict the
# dataset uses -- do not pass a separately derived hospital list/mapping.
# NOTE: med_vocab_size here is MED_SIZE; the wrapper passes MED_SIZE + 1 to
# the encoder itself (MRH-R1).
# NOTE: time2vec_dim must match PatientGraphDataset(time2vec_dim=...).
model = MedRecommenderPerHosp(
    diag_code_vocab_size   = len(vocab['diag_code']) + 1,
    diag_cat_vocab_size    = len(vocab['diag_cat']) + 1,
    proc_vocab_size         = len(vocab['proc_text']) + 1,
    med_vocab_size          = MED_SIZE,
    hospital_vocab          = vocab['hospital'],
    d_model                 = 256,
    num_rgat_layers         = 3,
    num_rgat_heads          = 4,
    num_tree_passes         = 2,
    num_transformer_heads   = 4,
    num_transformer_layers  = 2,
    num_cross_attn_heads    = 4,
    time2vec_dim            = 8,
    num_decoder_heads       = 4,
    num_decoder_layers      = 2,
    num_experts             = 4,
    adapter_rank            = None,
    dropout                 = 0.1,
    tie_med_embeddings      = True,    # MRH-A
    use_med_nodes           = True,    # MRH-C  (False = ablation without decoder B3)
    use_node_attention      = True,    # v5.1   (False = ablation without node-level cross-attention)
    cross_node_types        = ('diag', 'proc', 'visit'),   # v5.1
).to(device)

# ---- Initialize corpus statistics (ONCE before training) ----
model.initialize_corpus_stats(train_df, vocab)

# The tied drug-token table is ONE parameter, so model.parameters() lists it once:
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

# ---- Training loop ----
from decoder_v7 import DualScorerAuxLoss
dual_aux_loss = DualScorerAuxLoss(weight=0.2)   # (its rewrite, E1, is handled in the LOSS section)

# patient_graph_construction_v5.collate_batch returns a 5-tuple.
model.train()
for batch in train_loader:
    g, labels, prev_meds, hids, indices = batch
    g = g.to(device)
    labels = labels.to(device)
    prev_meds = prev_meds.to(device)

    probs, logits, chronic_logits, acute_logits = model(
        g        = g,
        hosp_ids = hids,         # list[str], straight from collate_batch
        prev_med = prev_meds,    # MRH-R2
    )

    # Main task loss
    task_loss = F.binary_cross_entropy(probs, labels)

    # MRH-B1: leak-free "given in any earlier visit" mask from the graph
    prior_drug_mask = model.compute_prior_drug_mask(g)

    # Auxiliary dual scorer loss
    aux_loss  = dual_aux_loss(
        chronic_logits  = chronic_logits,
        acute_logits    = acute_logits,
        labels          = labels,
        prior_drug_mask = prior_drug_mask,
    )

    # Total loss (task + decoder auxiliary)
    total_loss = task_loss + aux_loss

    optimizer.zero_grad()
    total_loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()

# ---- Inference ----
model.eval()
with torch.no_grad():
    g, labels, prev_meds, hids, indices = next(iter(val_loader))
    probs, logits, _, _ = model(
        g        = g.to(device),
        hosp_ids = hids,
        prev_med = prev_meds.to(device),
    )
    predictions = (probs > PRED_THRESHOLD).float()
"""

############ New Longitudinal based MedRecommenderPerHosp logic (v5.1 — medication-aware, node-level cross-attention, no InfoMax)
######################################################################
######################################################################

########################################################
########################################################


# ---------------------------
# Metrics and evaluation (threshold fixed to 0.3)
# ---------------------------
#def evaluate(model, loader, device, thresholds=None):
#def evaluate(model, loader, device, threshold=PRED_THRESHOLD):
#    model.eval()
#    all_probs, all_labels = [], []
#    with torch.no_grad():
#        for g, token_ids, node_types, node_freq, node_importance, y, hids, indices in loader:
#            g = g.to(device) #  on GPU
            
#            token_ids = token_ids.to(device)             
#            node_types = node_types.to(device) 
#            node_freq = node_freq.to(device)
#            node_importance = node_importance.to(device)
            
#            probs, logits = model(g, token_ids, node_types, node_freq, node_importance, hids)
            #probs = torch.sigmoid(logits)
#            all_probs.append(probs.cpu().numpy())
#            all_labels.append(y.numpy())

#    if len(all_probs) == 0:
#        return {'F1': 0.0, 'Jaccard': 0.0, 'PRAUC': 0.0}
#    probs = np.vstack(all_probs)
#    labels = np.vstack(all_labels)

    # remove examples with no positive labels (cannot compute PRAUC)
#    mask = labels.sum(axis=1) > 0
#    if mask.sum() == 0:
#        return {'F1': 0.0, 'Jaccard': 0.0, 'PRAUC': 0.0}
#    probs = probs[mask]
#    labels = labels[mask]

    ################################
    # Dynamic Top-K (based on average label count)
    #avg_k = int(labels.sum(axis=1).mean())
    #binarized = np.zeros_like(probs)
    #for i in range(probs.shape[0]):
    #   top_k_idx = np.argsort(probs[i])[-avg_k:]
    #   binarized[i, top_k_idx] = 1
    #
    ###############################
    
    ##################
    # REMOVE DYNAMIC TOP-K and using fixed PRED_THRESHOLD
#    binarized = (probs > threshold).astype(int)
    #
    ####################
    
    #if thresholds is None:
    #   binarized = (probs > 0.3).astype(int)
    #else:
    #   if thresholds.ndim == 1:  # per-label thresholds
    #      binarized = (probs > thresholds.reshape(1, -1)).astype(int)
    #   else:
    #      binarized = (probs > thresholds).astype(int)

#    return {
#        'F1': f1_score(labels, binarized, average='micro', zero_division=0),
#        'Jaccard': jaccard_score(labels, binarized, average='micro', zero_division=0),
#        'PRAUC': average_precision_score(labels, probs, average='micro'),
#    }


########################################################
########################################################


#######################################################
#######################################################
#######################################################
############ New Longitudinal based LOSS — v5.1 (medication-aware; usage aligned with model v5.1)

"""
=============================================================================
MODIFIED LOSS FUNCTIONS  (v5 = v4 + MEDICATION INFORMATION)
=============================================================================

NEW IN v5.1 (LOSS-N1) -- NO CHANGE TO ANY LOSS MATH
  The decoder's node-level cross-attention (decoder_v7.py / encoder v6.1 /
  med_recommender_per_hosp_v5.py v5.1) lives entirely inside the model; the
  model still returns (probs, logits, chronic_logits, acute_logits), so every
  function and class below is numerically identical to v5. What changed:
    * the USAGE EXAMPLE now matches the current model API. It still showed the
      pre-InfoMax-removal call (`training=True`, a 5-tuple with `infomax_loss`,
      and `+ infomax_loss` in the Phase 2 loss); the current model takes no
      `training` argument, returns a 4-tuple and has no InfoMax term, so that
      example would raise at the first unpack.
    * the parse_med_ids import fallback now points to decoder_v7.py.

NEW IN v5 (approved: LOSS-R1, R2, A1, A2, A3, B1, C) -- matches
patient_graph_construction_v5.py / patient_graph_encoder_v6.py (v6.1) /
decoder_v7.py / med_recommender_per_hosp_v5.py (v5.1):

LOSS-R1  `build_drug_freq_weights` no longer drops medication id 0
         (`vocab['med'].get(m) or vocab['med'].get(str(m))` returned None for
         a falsy id 0, so medication 0 got frequency 0 and therefore the
         HIGHEST weight, as if it were the rarest drug). It now uses the
         dataset's `parse_med_ids`, i.e. exactly the label's parser.
LOSS-R2  Docstrings / usage updated. `prior_drug_mask` is no longer "not yet
         wired up": it is `model.compute_prior_drug_mask(g)` ([B, M], 1 if the
         drug was given in ANY earlier visit, built from the graph's past-only
         medication nodes -> leak-free).
LOSS-A1  NEW `ConditionalDualScorerAuxLoss` (E1, the rewrite of the decoder
         file's DualScorerAuxLoss). The old loss used `labels * prior` as both
         the BCE target and the weight, so only target = 1 elements counted
         (positive-only loss: it could only push logits up, never learn to
         separate drugs). The new loss is conditional:
           chronic : BCE(chronic_logits, labels) over drugs with prior = 1
                     ("continue or stop?")
           acute   : BCE(acute_logits,   labels) over drugs with prior = 0
                     ("start a new drug or not?")
         each averaged over its own candidate set (empty set -> 0).
LOSS-A2  Optional `acute_pos_weight` (default None = neutral). New starts are
         rare among the non-prior drugs; a value > 1 up-weights those
         positives (recall vs precision trade-off).
LOSS-A3  The class lives in THIS file, same constructor/forward interface as
         the old one. The old `DualScorerAuxLoss` in the decoder file is left
         untouched but should no longer be used.
LOSS-B1  `prior_drug_mask` is now passed to LabelSmoothBCE and
         approx_ndcg_loss in EVERY phase (it used to be Phase 3 only).
LOSS-C   `approx_ndcg_loss(cont_weight=2.0, new_weight=1.0)`: the continuation /
         new-start pair weights are configurable. The defaults reproduce the
         previous hard-coded behaviour (1 + prior) exactly.

All other loss math is unchanged: position-aware DCG weighting, gap-aware
weighting, soft labels, asymmetric smoothing, focal modulation and per-drug
frequency weighting.

PRED_THRESHOLD is the project's single global recommendation threshold,
defined once elsewhere (e.g. PRED_THRESHOLD = 0.3); it must exist before
approx_ndcg_loss / LabelSmoothBCE are called.

-----------------------------------------------------------------------
CARRIED FORWARD -- `is_recurring` -> `prior_drug_mask` DISTINCTION:
-----------------------------------------------------------------------
The dataset's node-level `is_recurring` (diag/proc/med nodes) is NOT a drug-
indexed mask and must never be passed in here. `prior_drug_mask` is indexed
PER DRUG: "was THIS drug prescribed to this patient in a prior visit".
=============================================================================
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# LOSS-R1: use the dataset's medication parser (same ids as the label).
try:
    from patient_graph_construction_v5 import parse_med_ids
except ImportError:
    try:
        from decoder_v7 import parse_med_ids
    except ImportError:
        if 'parse_med_ids' not in globals():     # e.g. all cells in one notebook
            raise ImportError(
                "parse_med_ids not found: import it from "
                "patient_graph_construction_v5 (or define it in this namespace).")


# =============================================================================
# approx_ndcg_loss   (unchanged from v3)
# =============================================================================

def approx_ndcg_loss(
    logits,
    labels,
    temperature      = 1.0,
    margin           = 0.3,    # ranking-loss hyperparameter, NOT a
                               # threshold -- see module docstring
    prior_drug_mask  = None,   # [M] float, 1 if THIS DRUG was prescribed
                               # to this patient in a prior visit (do NOT
                               # pass the dataset's node-level
                               # is_recurring here -- see module
                               # docstring; it's indexed over diagnosis/
                               # procedure codes, not drugs)
    drug_weights     = None,   # [M] float, per-drug importance
    position_aware   = True,   # use DCG-style position weighting
    gap_aware        = True,   # use score-gap weighting
    cont_weight      = 2.0,    # LOSS-C: pair weight of continuation positives
                               # (prior_drug_mask = 1); 2.0 = previous behaviour
    new_weight       = 1.0,    # LOSS-C: pair weight of new-start positives
                               # (prior_drug_mask = 0); 1.0 = previous behaviour
):
    """
    Enhanced approximate NDCG pairwise ranking loss.

    Preserved from current:
      - Pairwise pos vs neg structure
      - Softplus ranking loss
      - Margin (default 0.3)
      - Graceful handling of empty pos/neg
      - Normalization to prevent magnitude explosion

    Improvements:
      - Soft label support
         Label value used as pair weight (not hard threshold)
         -> Drug prescribed 90% of time weighted more than 51%

      - Position-aware DCG weighting
         Pairs involving top-ranked positives matter more
         Weight = 1 / log2(rank + 1) for each positive
         -> Missing a top-ranked drug penalized more heavily

      - Score-gap-aware weighting
         Hard pairs (pos and neg scores close together) weighted more
         Weight = sigmoid(-gap * scale) -> 1 for hard, 0 for easy
         -> Focuses training on boundary/uncertain cases

      - Longitudinal-aware weighting
         Chronic drugs (prior_drug_mask=1, i.e. this drug was already
         being taken) get higher pair weight
         -> Model learns to consistently rank continuation meds highly

      - Per-drug importance weighting
         Optional drug_weights [M] modulates pair contributions
         -> Can be set to global IDF or frequency-inverse weights

    Parameters
    ----------
    logits          : [M]        raw logit scores per drug
    labels          : [M]        ground truth (0.0-1.0, supports soft labels)
    temperature     : float      logit scaling (higher = softer)
    margin          : float      ranking margin (default 0.3, hyperparameter,
                                  NOT a threshold -- see module docstring)
    prior_drug_mask : [M] or None  1.0 if this drug was prescribed to this
                                    patient in a PRIOR visit (per-drug,
                                    NOT the dataset's node-level
                                    is_recurring -- see module docstring)
    drug_weights    : [M] or None  per-drug importance weights
    position_aware  : bool       use DCG position weighting
    gap_aware       : bool       use score-gap weighting
    cont_weight     : float      pair weight of continuation positives
                                  (default 2.0 -> identical to v4's 1 + prior)
    new_weight      : float      pair weight of new-start positives
                                  (default 1.0 -> identical to v4)

    Returns
    -------
    loss : scalar
    """
    device = logits.device

    # Temperature scaling (preserved from current)
    scores = logits / max(temperature, 1e-8)              # [M]

    # Soft label support: use label value as weight.
    pos_mask   = labels > PRED_THRESHOLD                    # [M] bool
    neg_mask   = ~pos_mask                                 # [M] bool

    if pos_mask.sum() == 0 or neg_mask.sum() == 0:
        return torch.tensor(0.0, device=device)

    pos_scores   = scores[pos_mask]                        # [P]
    neg_scores   = scores[neg_mask]                        # [N]
    pos_labels   = labels[pos_mask]                        # [P]  soft weights
    neg_labels   = 1.0 - labels[neg_mask]                 # [N]  soft weights

    P = pos_scores.size(0)
    N = neg_scores.size(0)

    # ---- Pairwise score differences ----
    pos_2d  = pos_scores.unsqueeze(1)                     # [P, 1]
    neg_2d  = neg_scores.unsqueeze(0)                     # [1, N]
    pair_diff = neg_2d - pos_2d + margin                  # [P, N]

    # ---- Base pairwise loss (softplus, preserved) ----
    pair_loss = F.softplus(pair_diff)                     # [P, N]

    # ---- Soft label pair weights ----
    pos_w = pos_labels.unsqueeze(1)                       # [P, 1]
    neg_w = neg_labels.unsqueeze(0)                       # [1, N]
    soft_weights = pos_w * neg_w                          # [P, N]

    # ---- Position-aware DCG weighting ----
    if position_aware:
        pos_rank   = torch.argsort(
            torch.argsort(pos_scores, descending=True)
        ).float() + 1.0                                   # [P]  1-indexed
        dcg_weight = 1.0 / torch.log2(pos_rank + 1.0)    # [P]  DCG weights
        dcg_weight = dcg_weight / (dcg_weight.sum() + 1e-8)  # normalize
        pos_dcg_w  = dcg_weight.unsqueeze(1)              # [P, 1]
    else:
        pos_dcg_w  = torch.ones(P, 1, device=device) / P

    # ---- Score-gap-aware weighting ----
    if gap_aware:
        score_gap  = pos_2d - neg_2d                      # [P, N]  pos-neg gap
        gap_weight = torch.sigmoid(-score_gap * 2.0)      # [P, N]  1=hard, 0=easy
    else:
        gap_weight = torch.ones(P, N, device=device)

    # ---- Longitudinal-aware weighting ----
    if prior_drug_mask is not None:
        # LOSS-C: continuation drugs (prior_drug_mask=1) get `cont_weight`,
        # new drugs (prior_drug_mask=0) get `new_weight`
        # (defaults 2.0 / 1.0 == the previous hard-coded 1 + prior).
        rec_pos    = prior_drug_mask[pos_mask].float()    # [P]
        long_w     = (new_weight + (cont_weight - new_weight) * rec_pos).unsqueeze(1)   # [P, 1]
    else:
        long_w     = torch.ones(P, 1, device=device)

    # ---- Per-drug importance weighting ----
    if drug_weights is not None:
        dw_pos     = drug_weights[pos_mask].unsqueeze(1)  # [P, 1]
        dw_neg     = drug_weights[neg_mask].unsqueeze(0)  # [1, N]
        drug_pair_w= dw_pos * dw_neg                      # [P, N]
    else:
        drug_pair_w= torch.ones(P, N, device=device)

    # ---- Combine all weights ----
    combined_weights = (
        soft_weights   *   # soft label confidence
        pos_dcg_w      *   # DCG position
        gap_weight     *   # hard pair focus
        long_w         *   # continuation-drug priority
        drug_pair_w        # per-drug importance
    )                                                      # [P, N]

    # ---- Weighted loss ----
    weighted_loss = (pair_loss * combined_weights).sum()

    # ---- Normalization ----
    weight_sum = combined_weights.sum() + 1.0
    loss       = weighted_loss / weight_sum

    return loss


# =============================================================================
# LabelSmoothBCE   (unchanged from v3)
# =============================================================================

class LabelSmoothBCE(nn.Module):
    """
    Enhanced Label-Smoothed Binary Cross-Entropy.

    Preserved from current:
      - Label smoothing concept
      - BCEWithLogitsLoss backbone
      - smoothing parameter (default 0.05)

    Improvements:
      - Asymmetric smoothing
         pos_smooth and neg_smooth separate
         Medical domain: false negative worse than false positive
         -> pos: less smoothing (keep confident about needed drugs)
         -> neg: slightly more smoothing (tolerate near-miss drugs)

      - Per-drug frequency weighting
         Rare drugs get higher loss weight (harder to learn)
         Common drugs get lower weight (model already learns these)
         Optional: pass drug_freq_weights [M] at forward time

      - Focal modulation
         Down-weights easy examples (model already confident)
         Up-weights hard examples (model uncertain)
         Controlled by gamma (default 0.0 = disabled)
         -> Set gamma=1.0 or 2.0 to enable focal behavior

      - Longitudinal soft label support
         Continuation drugs (prior_drug_mask=1, i.e. this exact drug was
         already being taken by this patient): slightly reduce pos
         smoothing -> model should be very confident about continuing a
         medication the patient is already on
         New drugs (prior_drug_mask=0): standard smoothing applies

    Parameters
    ----------
    smoothing     : float  base smoothing (default 0.05, preserved)
    pos_smooth    : float  positive label smoothing (default smoothing/2)
                           asymmetric: pos smoothed LESS than neg
    neg_smooth    : float  negative label smoothing (default smoothing)
    gamma         : float  focal loss exponent (0=disabled, 1-2=focal)
    """

    def __init__(
        self,
        smoothing  = 0.05,
        pos_smooth = None,   # defaults to smoothing / 2
        neg_smooth = None,   # defaults to smoothing
        gamma      = 0.0,    # focal modulation (0 = disabled)
    ):
        super().__init__()
        self.smoothing  = smoothing
        self.pos_smooth = pos_smooth if pos_smooth is not None \
                          else smoothing / 2.0
        self.neg_smooth = neg_smooth if neg_smooth is not None \
                          else smoothing
        self.gamma      = gamma

    def forward(
        self,
        logits,                  # [B, M]  raw logits
        targets,                 # [B, M]  ground truth (0.0 or 1.0)
        drug_freq_weights = None,# [M]     per-drug frequency weights
        prior_drug_mask   = None,# [B, M]  1.0 if this drug was prescribed
                                  # to this patient in a PRIOR visit. Do
                                  # NOT pass the dataset's node-level
                                  # is_recurring here (see module
                                  # docstring -- it's indexed over
                                  # diagnosis/procedure codes, not drugs,
                                  # and isn't shaped [B, M]).
    ):
        """
        Parameters
        ----------
        logits            : [B, M]  raw logits from decoder
        targets           : [B, M]  ground truth labels (0/1)
        drug_freq_weights : [M]     optional per-drug weights
                                    (rare drugs -> higher weight)
        prior_drug_mask   : [B, M]  optional per-(patient, drug) mask,
                                    1.0 if this drug is a continuation
                                    from a prior visit (same concept and
                                    shape as DualScorerAuxLoss's
                                    prior_drug_mask in
                                    patient_hospital_decoder_v5.py)

        Returns
        -------
        loss : scalar
        """
        B, M   = logits.shape
        device = logits.device

        # ---- Asymmetric label smoothing ----
        pos_target = torch.full_like(targets, 1.0 - self.pos_smooth)
        neg_target = torch.full_like(targets, self.neg_smooth)

        # Longitudinal soft label support.
        if prior_drug_mask is not None:
            # Continuation positive drugs: reduce smoothing further
            continuation_mask = (targets > PRED_THRESHOLD) & (prior_drug_mask > PRED_THRESHOLD)
            pos_target[continuation_mask] = 1.0 - (self.pos_smooth / 2.0)

        # Build smoothed targets.
        targets_smooth = torch.where(
            targets > PRED_THRESHOLD,
            pos_target,
            neg_target,
        )                                                  # [B, M]

        # ---- Per-element BCE (no reduction) ----
        bce_per_element = F.binary_cross_entropy_with_logits(
            logits,
            targets_smooth,
            reduction = 'none',
        )                                                  # [B, M]

        # ---- Focal modulation ----
        if self.gamma > 0.0:
            probs    = torch.sigmoid(logits)               # [B, M]
            p_t      = torch.where(
                targets > PRED_THRESHOLD,
                probs,
                1.0 - probs,
            )                                              # [B, M]
            focal_w  = (1.0 - p_t).pow(self.gamma)        # [B, M]
            bce_per_element = focal_w * bce_per_element    # [B, M]

        # ---- Per-drug frequency weighting ----
        if drug_freq_weights is not None:
            dfw = drug_freq_weights.to(device)             # [M]
            dfw = dfw / (dfw.mean() + 1e-8)               # normalize
            dfw = dfw.unsqueeze(0)                         # [1, M]
            bce_per_element = bce_per_element * dfw        # [B, M]

        # ---- Mean reduction ----
        loss = bce_per_element.mean()

        return loss


# =============================================================================
# ConditionalDualScorerAuxLoss   (NEW -- LOSS-A1/A2/A3, replaces the decoder
# file's positive-only DualScorerAuxLoss)
# =============================================================================

class ConditionalDualScorerAuxLoss(nn.Module):
    """
    Supervises the decoder's chronic and acute scorers on the decision each
    one is responsible for.

      chronic scorer : "of the drugs this patient already had in an earlier
                        visit (prior_drug_mask = 1), which are continued?"
                        -> BCE(chronic_logits, labels) over those drugs only
      acute scorer   : "of the drugs the patient did NOT have before
                        (prior_drug_mask = 0), which are newly started?"
                        -> BCE(acute_logits, labels) over those drugs only

    Both negatives AND positives contribute (the v4 loss used
    labels * prior as target and weight, i.e. positives only). Each branch is
    averaged over its own candidate set; a branch with no candidate in the
    batch contributes 0.

    Parameters
    ----------
    weight          : float  overall scale (default 0.2, as before)
    acute_pos_weight: float or None
                      LOSS-A2. Up-weights the (rare) positives of the acute
                      branch. None (default) = plain BCE.

    Same call interface as the old DualScorerAuxLoss:
        loss = aux(chronic_logits, acute_logits, labels, prior_drug_mask)
    prior_drug_mask : [B, M] -- use model.compute_prior_drug_mask(g)
    """

    def __init__(self, weight=0.2, acute_pos_weight=None):
        super().__init__()
        self.weight = weight
        self.acute_pos_weight = acute_pos_weight

    def forward(
        self,
        chronic_logits,    # [B, M]
        acute_logits,      # [B, M]
        labels,            # [B, M]  ground truth
        prior_drug_mask,   # [B, M]  1 if the drug was given in an earlier visit
    ):
        if prior_drug_mask is None:
            return torch.tensor(0.0, device=chronic_logits.device)

        prior = (prior_drug_mask.to(chronic_logits.device) > 0.5).float()   # [B, M]
        chronic_cand = prior                                                # continue-or-stop set
        acute_cand   = 1.0 - prior                                          # new-start set

        chronic_bce = F.binary_cross_entropy_with_logits(
            chronic_logits, labels, reduction='none')                       # [B, M]

        if self.acute_pos_weight is not None:
            pw = torch.tensor(float(self.acute_pos_weight),
                              device=acute_logits.device, dtype=acute_logits.dtype)
            acute_bce = F.binary_cross_entropy_with_logits(
                acute_logits, labels, reduction='none', pos_weight=pw)      # [B, M]
        else:
            acute_bce = F.binary_cross_entropy_with_logits(
                acute_logits, labels, reduction='none')                     # [B, M]

        chronic_loss = (chronic_bce * chronic_cand).sum() / chronic_cand.sum().clamp(min=1.0)
        acute_loss   = (acute_bce   * acute_cand).sum()   / acute_cand.sum().clamp(min=1.0)

        return self.weight * (chronic_loss + acute_loss)


# =============================================================================
# DRUG FREQUENCY WEIGHT BUILDER   (unchanged -- keys off drug_id only,
# untouched by the diag/proc/visit/hospital graph rewrite)
# =============================================================================

def build_drug_freq_weights(dataframe, vocab, med_size, device=None):
    """
    Builds per-drug frequency weights for use in LabelSmoothBCE.

    Rare drugs -> higher weight (model needs to focus on them)
    Common drugs -> lower weight (model already learns these easily)

    Weight = 1 / log(1 + freq_normalized)

    Parameters
    ----------
    dataframe : pd.DataFrame  training dataframe
    vocab     : dict          vocab with 'med' sub-dict
    med_size  : int
    device    : torch.device  optional

    Returns
    -------
    weights : torch.FloatTensor [med_size]
    """
    import numpy as np

    freq = np.zeros(med_size, dtype=np.float32)
    N    = len(dataframe)

    for _, row in dataframe.iterrows():
        # LOSS-R1: dataset parser; `0 <= mid` check instead of the old
        # `get(m) or get(str(m))`, which silently dropped medication id 0.
        for mid in parse_med_ids(row.get('drug_id', []), vocab['med']):
            if 0 <= mid < med_size:
                freq[mid] += 1

    freq_norm = freq / (N + 1e-8)
    weights = 1.0 / (np.log1p(freq_norm * N) + 1.0)
    weights = weights / (weights.mean() + 1e-8)

    w_tensor = torch.FloatTensor(weights)
    if device is not None:
        w_tensor = w_tensor.to(device)

    return w_tensor


# =============================================================================
# USAGE IN TRAINING LOOP
# =============================================================================
"""
# NOTE: PRED_THRESHOLD is the project's single global recommendation
# threshold, defined once elsewhere in the pipeline (e.g.
# PRED_THRESHOLD = 0.3). approx_ndcg_loss and LabelSmoothBCE both use it
# internally for label/mask binarization -- it is not passed as an
# argument to either, just referenced as a global.

# ---- Initialize loss functions ----
criterion = LabelSmoothBCE(
    smoothing  = 0.05,
    pos_smooth = 0.025,      # pos smoothed LESS (asymmetric)
    neg_smooth = 0.05,       # neg smoothed more
    gamma      = 1.0,        # mild focal modulation
)

# LOSS-A1/A2/A3: the conditional dual-scorer loss (replaces the decoder file's
# DualScorerAuxLoss). acute_pos_weight=None -> plain BCE on the acute branch;
# try e.g. 3.0 to favour recall on newly started drugs.
dual_aux_loss = ConditionalDualScorerAuxLoss(weight=0.2, acute_pos_weight=None)

# ---- Build drug frequency weights (once before training; LOSS-R1: id 0 is
# now counted) ----
drug_freq_weights = build_drug_freq_weights(
    train_df, vocab, MED_SIZE, device
)

# ---- In the training loop (MedRecommenderPerHosp v5.1 outputs) ----
# g, labels, prev_meds, hids, indices = batch            # 5-tuple (E1)
# probs, logits, chronic_logits, acute_logits = model(
#     g=g.to(device), hosp_ids=hids, prev_med=prev_meds.to(device)
# )
#
# LOSS-R2: the per-(patient, drug) "given in any earlier visit" mask now comes
# straight from the model (leak-free, built from past-only medication nodes):
# prior_drug_mask = model.compute_prior_drug_mask(g.to(device))      # [B, M]
#
# aux_loss = dual_aux_loss(chronic_logits, acute_logits, labels, prior_drug_mask)
# (L_reg, if used, is the regularization term defined in the TRAINING STRATEGY.)

# LOSS-B1: prior_drug_mask is passed in EVERY phase.

# Phase 1 (graph structure):
L_bce  = criterion(logits, labels, prior_drug_mask = prior_drug_mask)
L_rank = torch.stack([
    approx_ndcg_loss(
        logits[i], labels[i],
        temperature = 1.5,       # higher temp in Phase 1 (softer)
        margin      = 0.3,       # ranking-loss hyperparameter, not a threshold
        position_aware = True,
        gap_aware      = True,
        prior_drug_mask = prior_drug_mask[i],
        # cont_weight=2.0, new_weight=1.0 are the defaults (== v4 behaviour);
        # LOSS-C: raise new_weight (or lower cont_weight) to emphasise new starts.
    )
    for i in range(logits.size(0))
]).mean()
loss = L_bce + 0.05 * L_rank + aux_loss

# Phase 2 (full encoder + global decoder):
L_bce  = criterion(
    logits, labels,
    drug_freq_weights = drug_freq_weights,
    prior_drug_mask   = prior_drug_mask,
)
L_rank = torch.stack([
    approx_ndcg_loss(
        logits[i], labels[i],
        temperature    = 1.0,
        margin         = 0.3,
        position_aware = True,
        gap_aware      = True,
        drug_weights   = drug_freq_weights,
        prior_drug_mask = prior_drug_mask[i],
    )
    for i in range(logits.size(0))
]).mean()
loss = L_bce + 0.05 * L_rank + aux_loss

# Phase 3 (hospital adaptation):
L_bce  = criterion(
    logits, labels,
    drug_freq_weights = drug_freq_weights,
    prior_drug_mask   = prior_drug_mask,     # [B, M]
)
L_rank = torch.stack([
    approx_ndcg_loss(
        logits[i], labels[i],
        temperature      = 0.8,    # lower temp in Phase 3 (sharper)
        margin           = 0.3,
        position_aware   = True,
        gap_aware        = True,
        drug_weights     = drug_freq_weights,
        prior_drug_mask  = prior_drug_mask[i],
    )
    for i in range(logits.size(0))
]).mean()
loss = L_bce + 0.03 * L_rank + aux_loss + L_reg
"""

############ New Longitudinal based LOSS (v5.1 — medication-aware)
#######################################################
#######################################################
#######################################################


#######################################################
#######################################################
#######################################################
############ New Longitudinal based TRAINING STRATEGY — v6.1 (medication-aware; decoder v7 node-level cross-attention)
############ (2 PHASES: backbone → TRUE hospital-indexed-only adaptation)

"""
=============================================================================
2-PHASE TRAINING STRATEGY — train_model  (v6 = v5 + MEDICATION INFORMATION;
2-phase philosophy UNCHANGED)
=============================================================================

CHANGE v6.1 (decoder v7: node-level cross-attention) -- NO TRAINING LOGIC CHANGE
  The decoder's drug tokens now cross-attend over the patient's diag / proc /
  visit node embeddings (decoder_v7.py, encoder v6.1, model v5.1). The model's
  call and 4-tuple return are unchanged, so model_forward / evaluate / the
  losses / the checkpoint logic need no edit. What this note records is how the
  NEW modules fit the 2-phase philosophy (checked by running train_model):
    * Phase 1 (everything trainable) trains them: decoder.node_proj, node_norm,
      key_type_emb and, per decoder transformer layer, hosp_cross_bias.
      (hosp_cross_bias is a per-hospital, per-head, per-node-type bias on the
      attention logits; in v6 it received exactly zero gradient, now it learns.)
    * Phase 2 keeps ALL of them FROZEN. They are SHARED weights, not
      hospital-indexed tables: hosp_cross_bias is a Linear applied to the
      hospital embedding, so hospital-specificity of the attention bias enters
      only through that hospital's row of decoder.hosp_emb, which IS one of the
      eight tables trained in Phase 2. The set of eight Phase 2 tables is
      therefore unchanged.
    * Freezing the encoder in Phase 2 also fixes the node embeddings the decoder
      attends over (node_out), in addition to the tied med table.
    * No cross-patient coupling was introduced (attention is per patient, with a
      per-patient padding mask), so each hospital's table rows still receive
      gradient only from that hospital's own samples.

CHANGE (InfoMax removal)
  * model_forward no longer takes/passes `training`; the model's forward()
    returns a 4-tuple (probs, logits, chronic_logits, acute_logits).
  * DEFAULT_LOSS_WEIGHTS['phase1'] has no 'infomax' entry any more, and the
    Phase 1 loss no longer contains an InfoMax term.
  * train/eval behaviour (dropout) is controlled only by model.train() /
    model.eval(), as before.
TS-A   `loss_weights` argument: per-phase weights of the auxiliary terms.
       The defaults are
         phase1: rank / aux / reg = 0.025 each
         phase2: rank / aux / reg = 0.0125 each
       (the BCE term always has weight 1). NOTE: the aux loss carries its own
       0.2 factor, so its EFFECTIVE weight is smaller than these numbers.
NEW IN v6 (approved: TS-R1, R2, R3, R4, TS-A, TS-B, TS-D) -- matches
patient_graph_construction_v5.py / patient_graph_encoder_v6.py /
decoder_v7.py / med_recommender_per_hosp_v5.py (v5.1) / loss_v5.py:

TS-R1  Batch plumbing: collate_batch now yields a 5-tuple
         0 g (batched heterograph)  1 labels [B, M]  2 prev_meds [B, M]
         3 hids list[str]           4 indices list[int]
       `move_batch_to_device` unpacks/moves all five; `model_forward` passes
       `prev_med=prev_meds` to the model. labels stay at index 1.
TS-R2  Loss wiring: `ConditionalDualScorerAuxLoss` replaces DualScorerAuxLoss,
       and the per-(patient, drug) mask
           prior_drug_mask = model.compute_prior_drug_mask(g)     # [B, M]
       (given in ANY earlier visit, leak-free) is passed to LabelSmoothBCE,
       approx_ndcg_loss (as prior_drug_mask[i]) and the aux loss, in BOTH
       phases. Before, the mask was None, so the aux loss was always 0.
TS-R3  The v6 decoder has an EIGHTH hospital-indexed table,
       `decoder.copy_prior.hosp_strength` [num_hospitals, 2] (per-hospital
       copy strength). It is now unfrozen in Phase 2, trained in its own
       optimizer group (LR_CORE) and regularized in compute_hospital_reg_loss.
       The rest of the copy prior (global_strength, patient_gate) and every
       other new medication module are SHARED and stay frozen in Phase 2.
TS-R4  Docstrings / import comments updated.
TS-A   `loss_weights` argument: per-phase weights of the auxiliary terms.
       The defaults are EXACTLY the previous hard-coded numbers
         phase1: rank / infomax / aux / reg = 0.025 each
         phase2: rank / aux / reg           = 0.0125 each
       (the BCE term always has weight 1). NOTE: the encoder already scales
       its InfoMax loss by its own infomax_weight (0.1), and the aux loss
       carries its own 0.2 factor, so the EFFECTIVE weights are smaller than
       these numbers (0.0025 and 0.005 in phase 1).
TS-B   The final checkpoint is now the BEST OF PHASE 1 AND PHASE 2: before
       Phase 2 starts, the best Phase 1 model is also saved as the final
       checkpoint and `best_overall_score` starts at Phase 1's best score, so
       Phase 2 only replaces it if it actually scores higher.
TS-D   `drug_freq_weights` argument (default None = previous behaviour):
       when given (build_drug_freq_weights(...) from loss_v5.py), it is passed
       to LabelSmoothBCE and approx_ndcg_loss in both phases.

TIED MED EMBEDDING: the shared drug-token / med-embedding table is a single
parameter (registered under the encoder). Phase 1 trains it; Phase 2's
freeze_all freezes it with the encoder, consistent with the philosophy that
the encoder and all shared weights are global. No code change is needed for it.

=============================================================================
(v5 notes below are retained)
=============================================================================

CHANGE FROM v4 (approved):

FIX F — `move_batch_to_device` AND `model_forward` REWRITTEN TO MATCH THE
HETEROGRAPH PIPELINE. NOTHING ABOUT THE 2-PHASE TRAINING PHILOSOPHY
CHANGED.

  patient_graph_v4.py's `collate_batch` returns 4 fields now, not 20:
      0 : g        batched dgl.heterograph
      1 : labels   [B, M]
      2 : hids     list[str]
      3 : indices  list[int]
  Every per-node flat tensor the old 20-field version carried
  (node_types, node_freq, is_recurring, visits_since_first,
  is_leaf_feat, ...) no longer exists as a separate field -- it lives on
  `g.nodes[ntype].data[...]` already, and moving `g` to device with
  `g.to(device)` carries all of it (node features AND edge weights)
  across in one call.

  `MedRecommenderPerHosp.forward` (patient_med_recommender_v4.py) takes
  `(g, hosp_ids, training)` -- not the ~18 keyword arguments the old
  `model_forward` built. Confirmed against the actual current source
  (not assumed) before writing this file: `collate_batch`'s return
  tuple and `MedRecommenderPerHosp.forward`'s parameter list were both
  parsed directly out of their files.

  Fix: `move_batch_to_device` now unpacks and returns the 4-field tuple
  (`g.to(device)`, `labels.to(device)`, `hids`, `indices`); `hids` and
  `indices` are left as plain Python lists, same as before, since
  they're not tensors. `model_forward` now calls
  `model(g=g, hosp_ids=hids, training=training)`. Everywhere `labels`
  was previously read out of the batch tuple at index 17, it's now at
  index 1 -- updated at all three call sites (Phase 1 loop, Phase 2
  loop, `evaluate()`).

  WHAT DID NOT CHANGE, BECAUSE IT DIDN'T NEED TO:
    - The 2-phase philosophy itself: Phase 1 still trains ALL parameters
      jointly on the combined data from every hospital; Phase 2 still
      freezes everything except the seven genuinely hospital-indexed
      embedding tables, each hospital's row in them still updated using
      only that hospital's own samples by construction of how
      `nn.Embedding` gradients work. NONE of this depends on how batches
      are shaped or how the model's forward signature looks -- it
      depends only on WHICH PARAMETERS require_grad, which is untouched.
    - `unfreeze_phase2_modules` / `freeze_phase2_modules`: confirmed
      (via direct check against patient_hospital_decoder_v5.py) that
      every attribute they reference -- `decoder.hosp_emb`,
      `decoder.hosp_adapter.hosp_U` / `hosp_bias` / `hosp_freq_bias`,
      `decoder.formulary_emb.gamma_U` / `beta_U` / `formulary_emb` --
      still exists, unchanged, in the current decoder. The decoder's own
      FIX 5/6 only touched `extract_longitudinal_features` and
      `forward()`, never any hospital-indexed embedding table. No
      changes needed here.
    - `compute_hospital_reg_loss`: same reasoning, same attributes,
      unchanged.
    - FIX E (all-zero-label filtering in `evaluate()`): logic unchanged,
      only the batch-unpacking around it updated.
    - FIX C (`evaluate()`'s `threshold` parameter actually used):
      unchanged.
    - Phase 2's per-parameter-group learning rates, warmup schedule,
      freeze/unfreeze calls, checkpoint selection logic: all unchanged.

  Also updated: the import comments at the top of this file, which
  pointed at now-renamed files (`patient_graph_decoder_v4` ->
  `patient_hospital_decoder_v5`; `patient_loss_v3` -> `patient_loss_v4`),
  and docstring references to `patient_graph_dataset_v3.collate_batch`
  -> `patient_graph_v4.collate_batch`.

Everything else in this file is unchanged from v4: the narrowed Phase 2
unfreeze list (FIX A + FIX B), the evaluate() `threshold` parameter fix
(FIX C), and the all-zero-label filtering in evaluate() (FIX E) are all
preserved exactly as they were.
=============================================================================
"""

import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

#from loss_v5 import (
#    approx_ndcg_loss, LabelSmoothBCE, ConditionalDualScorerAuxLoss,
#    build_drug_freq_weights,
#)
# (expects the globals EPOCHS, PATIENCE, LR, WEIGHT_DECAY, PRED_THRESHOLD,
#  CHECKPOINT_MODEL, CHECKPOINT_PHASE1 to be defined before this file)


# =============================================================================
# HELPER: MOVE BATCH TO DEVICE   (TS-R1 -- 5-field collate_batch output)
# =============================================================================

def move_batch_to_device(batch, device):
    """
    Unpacks and moves the batch from patient_graph_construction_v5.collate_batch
    to device.

    collate_batch returns 5 fields:
      0 : g          batched dgl.heterograph -- node features (per node type)
                      and per-relation edge weights travel with it;
                      g.to(device) moves everything in one call
      1 : labels     [B, M]
      2 : prev_meds  [B, M]   multi-hot of the last PAST visit's medications
      3 : hids       list[str]   -- not a tensor, left as-is
      4 : indices    list[int]   -- not a tensor, left as-is
    """
    g, labels, prev_meds, hids, indices = batch
    return g.to(device), labels.to(device), prev_meds.to(device), hids, indices


# =============================================================================
# HELPER: MODEL FORWARD   (TS-R1 -- passes prev_med)
# =============================================================================

def model_forward(model, batch_on_device):
    """
    Calls MedRecommenderPerHosp.forward(g, hosp_ids, prev_med).

    Returns:
      probs           [B, M]
      logits          [B, M]
      chronic_logits  [B, M]
      acute_logits    [B, M]
    """
    g, labels, prev_meds, hids, indices = batch_on_device
    return model(
        g        = g,
        hosp_ids = hids,
        prev_med = prev_meds,
    )
# =============================================================================
# HELPER: LR SCHEDULER WITH LINEAR WARMUP + COSINE DECAY   (unchanged)
# =============================================================================

def get_scheduler_with_warmup(optimizer, warmup_steps, total_steps):
    """
    Linear warmup for warmup_steps, then cosine decay to 0.
    """
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / \
                   float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# =============================================================================
# HELPER: COMPUTE VAL SCORE   (unchanged)
# =============================================================================

def compute_val_score(metrics):
    """Composite validation score."""
    return (0.4 * metrics['PRAUC']
            + 0.3 * metrics['F1']
            + 0.3 * metrics['Jaccard'])


# =============================================================================
# HELPER: FREEZE / UNFREEZE UTILITIES   (unchanged)
# =============================================================================

def freeze_all(model):
    for p in model.parameters():
        p.requires_grad = False


def unfreeze_all(model):
    for p in model.parameters():
        p.requires_grad = True


def freeze_module(module):
    for p in module.parameters():
        p.requires_grad = False


def unfreeze_module(module):
    for p in module.parameters():
        p.requires_grad = True


# =============================================================================
# HELPER: PHASE-2 (TRUE HOSPITAL-INDEXED-ONLY) FREEZE UTILITIES
# (unchanged from v4 -- FIX A + FIX B. Every attribute referenced here was
# re-confirmed to still exist, unchanged, in patient_hospital_decoder_v5.py
# before this file was written.)
# =============================================================================
#
# Hospital-specific (Phase 2 unfrozen), all nn.Embedding, indexed by
# hosp_ids -- gradient is per-row isolated by construction:
#   decoder.hosp_emb                          [num_hospitals, d]
#   decoder.hosp_adapter.hosp_U               [num_hospitals, med_size*rank]
#   decoder.hosp_adapter.hosp_bias            [num_hospitals, med_size]
#   decoder.hosp_adapter.hosp_freq_bias       [num_hospitals, med_size]
#   decoder.formulary_emb.gamma_U             [num_hospitals, rank]
#   decoder.formulary_emb.beta_U              [num_hospitals, rank]
#   decoder.formulary_emb.formulary_emb       [num_hospitals, d]
#   decoder.copy_prior.hosp_strength          [num_hospitals, 2]     (v6, TS-R3)
#
# Explicitly NOT hospital-specific under this definition (shared weights,
# frozen throughout Phase 2, only trained jointly in Phase 1):
#   decoder.film_gamma, decoder.film_beta, decoder.patient_norm
#   decoder.formulary_emb.gamma_V, decoder.formulary_emb.beta_V,
#     decoder.formulary_emb.drug_norm
#   decoder.hosp_adapter.hosp_V, decoder.hosp_adapter.hosp_gate,
#     decoder.hosp_adapter.long_gate, decoder.hosp_adapter.long_proj,
#     decoder.hosp_adapter.hosp_scale
#   decoder.dual_scorer.fusion_gate, chronic_router, acute_router
#   decoder.temp
#   (v6) decoder.copy_prior.global_strength / patient_gate,
#     decoder.hist_proj, decoder.med_ctx_proj / med_ctx_norm / med_ctx_gate /
#     med_absent, decoder.med_table (tied to the encoder), the dual scorer's
#     gate_hist_scale / gate_hist_bias
#   (v7) decoder.node_proj / node_norm / key_type_emb and
#     decoder.transformer.layers[*].hosp_cross_bias (a shared Linear on the
#     hospital embedding; its hospital-specific input is decoder.hosp_emb,
#     which IS trained in Phase 2)
#   The ENTIRE encoder (all of it is shared/global -- Phase 2 trains only
#   the decoder's hospital-indexed tables, per the stated philosophy).
# =============================================================================

def unfreeze_phase2_modules(model):
    """Unfreeze ONLY genuinely hospital-indexed embedding tables."""
    decoder = model.decoder
    unfreeze_module(decoder.hosp_emb)
    unfreeze_module(decoder.hosp_adapter.hosp_U)
    unfreeze_module(decoder.hosp_adapter.hosp_bias)
    unfreeze_module(decoder.hosp_adapter.hosp_freq_bias)
    unfreeze_module(decoder.formulary_emb.gamma_U)
    unfreeze_module(decoder.formulary_emb.beta_U)
    unfreeze_module(decoder.formulary_emb.formulary_emb)
    unfreeze_module(decoder.copy_prior.hosp_strength)            # TS-R3


def freeze_phase2_modules(model):
    """Freeze ONLY genuinely hospital-indexed embedding tables."""
    decoder = model.decoder
    freeze_module(decoder.hosp_emb)
    freeze_module(decoder.hosp_adapter.hosp_U)
    freeze_module(decoder.hosp_adapter.hosp_bias)
    freeze_module(decoder.hosp_adapter.hosp_freq_bias)
    freeze_module(decoder.formulary_emb.gamma_U)
    freeze_module(decoder.formulary_emb.beta_U)
    freeze_module(decoder.formulary_emb.formulary_emb)
    freeze_module(decoder.copy_prior.hosp_strength)              # TS-R3


# =============================================================================
# HELPER: HOSPITAL REGULARIZATION LOSS   (unchanged from v4)
# =============================================================================

def compute_hospital_reg_loss(decoder):
    return (
        1e-3 * (decoder.hosp_adapter.hosp_scale ** 2) +
        1e-4 * decoder.hosp_adapter.hosp_U.weight.norm(2) +
        1e-4 * decoder.hosp_adapter.hosp_bias.weight.norm(2) +
        1e-4 * decoder.hosp_adapter.hosp_freq_bias.weight.norm(2) +
        1e-4 * decoder.copy_prior.hosp_strength.weight.norm(2) +       # TS-R3
        1e-4 * sum(p.norm(2) for p in decoder.formulary_emb.parameters()) +
        1e-4 * sum(p.norm(2) for p in decoder.dual_scorer.fusion_gate.parameters())
    )


# =============================================================================
# LOSS WEIGHTS   (TS-A -- defaults == the previous hard-coded numbers)
# =============================================================================

DEFAULT_LOSS_WEIGHTS = {
    'phase1': {'rank': 0.025,  'aux': 0.025,  'reg': 0.025},
    'phase2': {'rank': 0.0125, 'aux': 0.0125, 'reg': 0.0125},
}

def _resolve_loss_weights(loss_weights):
    """
    Merges a (possibly partial) user override into DEFAULT_LOSS_WEIGHTS, e.g.
        loss_weights = {'phase1': {'aux': 0.2}, 'phase2': {'aux': 0.1}}
    Unknown phases / keys raise, so a typo cannot silently do nothing.
    (Phase 2 has no 'infomax' term: the encoder is frozen and InfoMax is off.)
    """
    lw = {ph: dict(d) for ph, d in DEFAULT_LOSS_WEIGHTS.items()}
    if loss_weights:
        for ph, d in loss_weights.items():
            if ph not in lw:
                raise KeyError(f"loss_weights: unknown phase '{ph}' (use 'phase1' / 'phase2')")
            for k, v in d.items():
                if k not in lw[ph]:
                    raise KeyError(
                        f"loss_weights['{ph}']: unknown key '{k}' (valid: {sorted(lw[ph])})")
                lw[ph][k] = float(v)
    return lw


# =============================================================================
# HELPER: TASK LOSSES   (TS-R2 + TS-D)
# =============================================================================

def compute_task_losses(criterion, logits, labels, prior_drug_mask, drug_freq_weights=None):
    """
    BCE-type loss and the per-patient ranking loss, both with the per-(patient,
    drug) prior_drug_mask [B, M] (TS-R2) and the optional per-drug frequency
    weights [M] (TS-D; None = previous behaviour).
    """
    L_bce  = criterion(
        logits, labels,
        drug_freq_weights = drug_freq_weights,
        prior_drug_mask   = prior_drug_mask,
    )
    L_rank = torch.stack([
        approx_ndcg_loss(
            logits[i], labels[i],
            drug_weights    = drug_freq_weights,
            prior_drug_mask = prior_drug_mask[i],
        )
        for i in range(logits.size(0))
    ]).mean()
    return L_bce, L_rank


# =============================================================================
# MAIN TRAINING FUNCTION   (2-phase structure/philosophy unchanged from v5;
# v6 adds TS-R1..R3 plumbing, TS-A loss weights, TS-B best-of-both checkpoint,
# TS-D optional drug frequency weights)
# =============================================================================

def train_model(
    model,
    train_loader,
    val_loader,
    device,
    epochs              = EPOCHS,
    patience            = PATIENCE,
    checkpoint_path     = CHECKPOINT_MODEL,
    checkpoint_path_phase1 = CHECKPOINT_PHASE1,
    loss_weights        = None,    # TS-A: per-phase overrides, see DEFAULT_LOSS_WEIGHTS
    drug_freq_weights   = None,    # TS-D: [M] tensor from build_drug_freq_weights, or None
):
    """
    2-phase training strategy.

    Phase 1 : GLOBAL BACKBONE — train ALL parameters jointly on the
              combined data from all hospitals.
    Phase 2 : HOSPITAL ADAPTATION — freeze everything except the EIGHT
              genuinely hospital-indexed embedding tables (the original seven
              + decoder.copy_prior.hosp_strength, TS-R3). Each hospital's row
              in these tables is updated using ONLY that hospital's own
              samples' gradients, by construction of how nn.Embedding
              gradients work -- true regardless of whether the dataloader
              mixes hospitals within a batch.

    NOTE (TS-R1): batches come from patient_graph_construction_v5.collate_batch,
    which returns (g, labels, prev_meds, hids, indices) -- 5 fields.

    NOTE (TS-B): the final checkpoint is the best of Phase 1 and Phase 2.

    NOTE (FIX E, carried over): validation scoring in both phases goes
    through `evaluate()` below, which filters out all-zero-label patients
    before computing PRAUC/F1/Jaccard.

    Parameters
    ----------
    model                  : MedRecommenderPerHosp
    train_loader           : DataLoader (collate_batch 5-tuple format)
    val_loader             : DataLoader (collate_batch 5-tuple format)
    device                 : torch.device
    epochs                 : int   max epochs per phase
    patience               : int   early stopping patience per phase
    checkpoint_path        : str   final best model path (best of both phases)
    checkpoint_path_phase1 : str   best backbone model path (end of Phase 1)
    loss_weights           : dict or None  TS-A, e.g. {'phase1': {'aux': 0.2}}
    drug_freq_weights      : torch.Tensor [M] or None   TS-D
    """
    train_losses = []
    val_praucs   = []

    lw = _resolve_loss_weights(loss_weights)
    lw1, lw2 = lw['phase1'], lw['phase2']
    print(f"  Loss weights: {lw}")

    if drug_freq_weights is not None:
        drug_freq_weights = drug_freq_weights.to(device)

    # ---- Loss functions ----
    criterion    = LabelSmoothBCE(smoothing=0.05)
    dual_aux     = ConditionalDualScorerAuxLoss(weight=0.2)     # TS-R2

    # ---- Shortcuts ----
    encoder = model.encoder
    decoder = model.decoder

    steps_per_epoch = len(train_loader)

    print("\n==============================")
    print("TRAINING — 2-PHASE MODEL (backbone → true hospital-indexed adaptation)")
    print("==============================")

    # ================================================================
    # PHASE 1 — GLOBAL BACKBONE TRAINING (ALL PARAMETERS TRAINABLE)
    # ================================================================

    print("\n==============================")
    print("PHASE 1 — GLOBAL BACKBONE TRAINING (all params trainable)")
    print("==============================")

    unfreeze_all(model)

    # model.parameters() lists the tied med embedding ONCE.
    p1_params = [p for p in model.parameters() if p.requires_grad]
    optimizer_p1 = torch.optim.AdamW(
        p1_params, lr=LR, weight_decay=WEIGHT_DECAY
    )

    warmup_steps_p1 = steps_per_epoch          # 1 epoch warmup
    total_steps_p1  = steps_per_epoch * epochs
    scheduler_p1    = get_scheduler_with_warmup(
        optimizer_p1, warmup_steps_p1, total_steps_p1
    )

    best_score = -1.0
    counter    = 0
    epoch_idx  = 0

    while counter < patience and epoch_idx < epochs:
        epoch_idx += 1
        model.train()
        total_loss, it = 0.0, 0
        start = time.time()

        for batch in tqdm(
            train_loader,
            desc=f"[Phase 1 — Global Backbone] Epoch {epoch_idx}"
        ):
            batch_dev = move_batch_to_device(batch, device)
            labels    = batch_dev[1]

            # Forward — all heads active
            probs, logits, chronic_logits, acute_logits = \
                model_forward(model, batch_dev)

            # TS-R2: leak-free "given in any earlier visit" mask, [B, M]
            prior_drug_mask = model.compute_prior_drug_mask(batch_dev[0])

            L_bce, L_rank = compute_task_losses(
                criterion, logits, labels, prior_drug_mask, drug_freq_weights
            )

            L_aux  = dual_aux(
                chronic_logits  = chronic_logits,
                acute_logits    = acute_logits,
                labels          = labels,
                prior_drug_mask = prior_drug_mask,
            )

            L_reg  = compute_hospital_reg_loss(decoder)

            # Full joint loss — everything is being trained, so
            # everything contributes to the objective. (TS-A weights;
            # defaults are the previous 0.025 each.)
            loss = (L_bce
                    + lw1['rank'] * L_rank
                    + lw1['aux']  * L_aux
                    + lw1['reg']  * L_reg)

            optimizer_p1.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(p1_params, 5.0)
            optimizer_p1.step()
            scheduler_p1.step()

            total_loss += loss.item()
            it += 1

        avg_loss = total_loss / max(it, 1)
        train_losses.append(avg_loss)
        print(
            f"[Phase 1] Epoch {epoch_idx} "
            f"loss={avg_loss:.4f} "
            f"time={time.time()-start:.1f}s"
        )

        val_metrics = evaluate(model, val_loader, device)
        print(
            f"  Val PRAUC: {val_metrics['PRAUC']:.4f}  "
            f"F1: {val_metrics['F1']:.4f}  "
            f"Jaccard: {val_metrics['Jaccard']:.4f}"
        )
        val_score = compute_val_score(val_metrics)

        if val_score > best_score:
            best_score = val_score
            torch.save(model.state_dict(), checkpoint_path_phase1)
            print("  ✅ Saved BEST PHASE 1 (BACKBONE) MODEL")
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                print("  Phase 1 early stopping.")
                break

    # TS-B: Phase 1's best score; Phase 2 must beat it to replace the final model.
    best_phase1_score = best_score

    # ================================================================
    # PHASE 2 — HOSPITAL ADAPTATION (TRUE HOSPITAL-INDEXED-ONLY)
    # ================================================================

    print("\n==============================")
    print("PHASE 2 — HOSPITAL ADAPTATION (hospital-indexed tables only)")
    print("==============================")

    print("  Loading best Phase 1 (backbone) checkpoint...")
    model.load_state_dict(torch.load(checkpoint_path_phase1))

    # TS-B: the Phase 1 best model is the initial "final" model; Phase 2 only
    # replaces it if it scores higher.
    torch.save(model.state_dict(), checkpoint_path)
    best_overall_score = best_phase1_score
    print(f"  Phase 1 best model saved as the initial FINAL model "
          f"(score={best_overall_score:.4f})")

    freeze_all(model)
    unfreeze_phase2_modules(model)

    # ---- LR groups for Phase 2 ----
    LR_CORE      = LR * 0.2    # hosp_emb, hosp_U, hosp_bias, formulary_emb, copy_prior.hosp_strength
    LR_FREQ_FORM = LR * 0.15   # hosp_freq_bias, gamma_U, beta_U

    optimizer_p2 = torch.optim.AdamW([
        {"params": decoder.hosp_emb.parameters(),                    "lr": LR_CORE},
        {"params": decoder.hosp_adapter.hosp_U.parameters(),         "lr": LR_CORE},
        {"params": decoder.hosp_adapter.hosp_bias.parameters(),      "lr": LR_CORE},
        {"params": decoder.formulary_emb.formulary_emb.parameters(), "lr": LR_CORE},
        {"params": decoder.copy_prior.hosp_strength.parameters(),    "lr": LR_CORE},     # TS-R3

        {"params": decoder.hosp_adapter.hosp_freq_bias.parameters(), "lr": LR_FREQ_FORM},
        {"params": decoder.formulary_emb.gamma_U.parameters(),       "lr": LR_FREQ_FORM},
        {"params": decoder.formulary_emb.beta_U.parameters(),        "lr": LR_FREQ_FORM},
    ], weight_decay=WEIGHT_DECAY)

    warmup_steps_p2 = max(1, steps_per_epoch // 2)   # shorter warmup
    total_steps_p2  = steps_per_epoch * epochs
    scheduler_p2    = get_scheduler_with_warmup(
        optimizer_p2, warmup_steps_p2, total_steps_p2
    )

    best_score = -1.0
    counter    = 0
    epoch_idx  = 0

    while counter < patience and epoch_idx < epochs:
        epoch_idx += 1
        model.train()
        total_loss, it = 0.0, 0
        start = time.time()

        for batch in tqdm(
            train_loader,
            desc=f"[Phase 2 — Hospital Adaptation] Epoch {epoch_idx}"
        ):
            batch_dev = move_batch_to_device(batch, device)
            labels    = batch_dev[1]

            # Forward (encoder frozen)
            probs, logits, chronic_logits, acute_logits = \
                model_forward(model, batch_dev)

            prior_drug_mask = model.compute_prior_drug_mask(batch_dev[0])   # TS-R2

            L_bce, L_rank = compute_task_losses(
                criterion, logits, labels, prior_drug_mask, drug_freq_weights
            )

            L_aux  = dual_aux(
                chronic_logits  = chronic_logits,
                acute_logits    = acute_logits,
                labels          = labels,
                prior_drug_mask = prior_drug_mask,
            )

            L_reg  = compute_hospital_reg_loss(decoder)

            # Lighter ranking weight (encoder frozen)
            # (TS-A weights; defaults are the previous 0.0125 each.)
            loss = (L_bce
                    + lw2['rank'] * L_rank
                    + lw2['aux']  * L_aux
                    + lw2['reg']  * L_reg)

            optimizer_p2.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 5.0
            )
            optimizer_p2.step()
            scheduler_p2.step()

            total_loss += loss.item()
            it += 1

        avg_loss = total_loss / max(it, 1)
        train_losses.append(avg_loss)
        print(
            f"[Phase 2] Epoch {epoch_idx} "
            f"loss={avg_loss:.4f} "
            f"time={time.time()-start:.1f}s"
        )

        val_metrics = evaluate(model, val_loader, device)
        print(
            f"  Val PRAUC: {val_metrics['PRAUC']:.4f}  "
            f"F1: {val_metrics['F1']:.4f}  "
            f"Jaccard: {val_metrics['Jaccard']:.4f}"
        )
        val_score = compute_val_score(val_metrics)
        val_praucs.append(val_score)

        # TS-B: save as FINAL only if it beats the best of Phase 1 AND all
        # earlier Phase 2 epochs
        if val_score > best_overall_score:
            best_overall_score = val_score
            torch.save(model.state_dict(), checkpoint_path)
            print(
                "  ✅ Saved BEST FINAL (HOSPITAL-ADAPTED) MODEL "
                f"(score={best_overall_score:.4f})"
            )

        if val_score > best_score:
            best_score = val_score
            counter    = 0
        else:
            counter += 1
            if counter >= patience:
                print("  Phase 2 early stopping.")
                break

    print("\n==============================")
    print(f"TRAINING COMPLETE")
    print(f"Best Phase 1 score : {best_phase1_score:.4f}")
    print(f"Best overall score : {best_overall_score:.4f}  (final checkpoint = best of both phases)")
    print("==============================")

    return train_losses, val_praucs


# =============================================================================
# EVALUATE FUNCTION
# FIX E (carried over, unchanged): filters out all-zero-label patients
# before computing PRAUC/F1/Jaccard, consistent with
# compute_hospital_scale_v3.py.
# FIX C (carried over, unchanged): `threshold` parameter is actually used,
# not silently overridden by the global.
# FIX F / TS-R1: batch unpacking goes through move_batch_to_device /
# model_forward (5-field collate_batch; labels at index 1, prev_meds at 2).
# evaluate() itself needed no change.
# =============================================================================

def _filter_valid_rows(probs_arr, labels_arr):
    """
    Drops any patient (row) whose label vector is all-zero (no positive
    drugs). Same filtering approach as compute_hospital_scale_v3.py's
    _filter_valid_rows(), kept local here to avoid a cross-file import
    for a two-line helper. Returns (probs, labels) as numpy arrays,
    possibly empty.
    """
    if len(labels_arr) == 0:
        return probs_arr, labels_arr
    valid_mask = labels_arr.sum(axis=1) > 0
    return probs_arr[valid_mask], labels_arr[valid_mask]


def evaluate(model, loader, device, threshold=PRED_THRESHOLD):
    """
    Evaluation loop.

    threshold : float, defaults to the project's global PRED_THRESHOLD.
                Actually used to binarize predictions (FIX C).

    FIX E: before computing PRAUC/F1/Jaccard, patients whose label
    vector is all-zero (no true positive drugs) are filtered out --
    consistent with compute_hospital_scale_v3.py's micro/macro/
    per-hospital metrics. If every patient in the loader happens to be
    all-zero-label (edge case), returns 0.0 for all three metrics rather
    than computing over an empty array.
    """
    model.eval()
    all_probs  = []
    all_labels = []

    with torch.no_grad():
        for batch in loader:
            batch_dev = move_batch_to_device(batch, device)
            labels    = batch_dev[1]

            probs, logits, _, _ = model_forward(model, batch_dev)

            all_probs.append(probs.cpu())
            all_labels.append(labels.cpu())

    all_probs  = torch.cat(all_probs,  dim=0).numpy()
    all_labels = torch.cat(all_labels, dim=0).numpy()

    # FIX E: filter all-zero-label patients before computing anything.
    all_probs, all_labels = _filter_valid_rows(all_probs, all_labels)

    from sklearn.metrics import (
        average_precision_score,
        f1_score,
        jaccard_score,
    )
    import numpy as np

    if len(all_labels) == 0 or all_labels.sum() == 0:
        return {'PRAUC': 0.0, 'F1': 0.0, 'Jaccard': 0.0}

    prauc   = average_precision_score(
        all_labels, all_probs, average='micro'
    )

    # FIX C: uses the local `threshold` parameter, not the bare global.
    preds   = (all_probs > threshold).astype(int)
    f1      = f1_score(all_labels, preds, average='micro', zero_division=0)
    jaccard = jaccard_score(
        all_labels, preds, average='micro', zero_division=0
    )

    return {'PRAUC': prauc, 'F1': f1, 'Jaccard': jaccard}

############ New Longitudinal based TRAINING STRATEGY (2-phase, v6.1 — medication-aware)
#####################################################
#####################################################
#####################################################

 

# ---------------------------
# Data loader helper
# ---------------------------
def load_data(seed, hospital_id):
    base = os.path.join(DATA_DIR, str(seed), str(hospital_id))
    with open(os.path.join(base, 'train.pkl'), 'rb') as f:
        train_df = pickle.load(f)
    with open(os.path.join(base, 'val.pkl'), 'rb') as f:
        val_df = pickle.load(f)
    with open(os.path.join(base, 'test.pkl'), 'rb') as f:
        test_df = pickle.load(f)
    return train_df, val_df, test_df




########################################################
########################################################
########################################################
############ New Longitudinal based MAIN: Runs per-seed — v5.1 (medication-aware + node-level cross-attention)
############ (2-PHASE train_model: backbone → hospital adaptation)

"""
=============================================================================
MODIFIED main()  — v5 (v4 + MEDICATION INFORMATION)
=============================================================================

NEW IN v5.1 (MAIN-N1) -- decoder node-level cross-attention (decoder v7)
  The decoder's drug tokens now cross-attend over the patient's diag / proc /
  visit node embeddings (encoder v6.1 returns them, model v5.1 passes them on).
  Nothing in the data / training / evaluation flow below needed to change: the
  model call, its 4-tuple output and the 5-field batches are the same.
    * Two module constants select the variant (defaults = node attention ON):
        USE_NODE_ATTENTION = True   False -> ablation: the decoder uses the single
                                    pooled patient token (v6 behaviour)
        CROSS_NODE_TYPES   = ('diag', 'proc', 'visit')   attention memory
    * Ablation runs must not overwrite the main run: with USE_NODE_ATTENTION =
      False every output name gets the suffix '_noNodeAttn' (checkpoints
      model_*_seed_<n>_noNodeAttn.pt, HALHGL_phase{1,2}_noNodeAttn.json,
      HALHGL_noNodeAttn.pdf). With the default the names are exactly as before.
    * Each phase JSON now also stores "run_config" (the two settings above).
    * Checkpoints from earlier versions (v6 decoder) do not load into this model.

NEW IN v5 (approved: MAIN-R1, R2, R3, R4, MAIN-H, MAIN-A, MAIN-B) -- matches
patient_graph_construction_v5.py / patient_graph_encoder_v6.py /
decoder_v7.py / med_recommender_per_hosp_v5.py (v5.1) / loss_v5.py /
training_strategy_v6.py / prauc_by_hospital_scale_v5.py:

MAIN-R1  evaluate_checkpoint unpacks collate_batch's 5-tuple
           (g, labels, prev_meds, hids, indices) -> labels = batch[1],
           prev_meds = batch[2], hids = batch[3]  (the old hids = batch[2]
           would now silently read the prev_meds TENSOR). It also collects
           prior_drug_mask = model.compute_prior_drug_mask(g) and prev_meds,
           filters them with the SAME all-zero-label row mask, and returns
           them: 7 outputs now (…, probs, labels, prior_drug_masks, prev_meds).
MAIN-R2  Precompute: build_global_idf / build_hospital_stats receive
           med_size=med_vocab_size; NEW med_cooc = build_med_cooccurrence(...).
MAIN-R3  Every PatientGraphDataset gets med_cooc=med_cooc. loo_stats=True for
           the TRAIN datasets only (their rows are part of the dataframe the
           medication statistics were computed on, so the sample's own label
           is removed from them); val/test use loo_stats=False.
MAIN-R4  compute_prauc_by_hospital_scale gets prior_drug_masks / prev_meds;
           imports, docstring and comments updated to the new file names.
MAIN-H   vocab['hospital'] is now 1-BASED (ids 1..H). Id 0 is the padding /
           unknown row of the encoder's hospital embedding, so the old 0-based
           mapping gave the first hospital an all-zero, untrained token.
           (The decoder's hospital tables get one unused row 0.)
MAIN-A   Module constants LOSS_WEIGHTS (None) and USE_DRUG_FREQ_WEIGHTS (False)
           are passed to train_model (loss_weights / drug_freq_weights). The
           defaults reproduce the previous behaviour exactly.
MAIN-B   Cross-seed mean ± std per hospital scale of the new-start metrics and
           the composite gain over the copy-last-visit baseline, printed and
           saved in each phase JSON under "scale_medication_summary".

MAIN-C (HIST-A/A2/B/C1) APPLIED: every PatientGraphDataset (train/val/test)
receives history_df=combined_full_df, the same dataframe patient_history is built
from, so earlier visits living in another split are found (visit-level splits).
The lookup is built once and shared; PatientGraphDataset.clear_history_cache() is
called each seed. A visit missing from history_df now raises ValueError.
Earlier visits' meds from any split are valid history input; only the current
visit's meds are the label.

CHANGE (InfoMax removal)
  * evaluate_checkpoint calls model_forward(model, batch_dev) without the
    `training` flag and unpacks the model's 4-tuple
    (probs, logits, chronic_logits, acute_logits).
  * MedRecommenderPerHosp(...) is built without infomax_weight /
    infomax_temperature.

NOTE: with train_model's best-of-both-phases rule (TS-B), if Phase 2 never beats
Phase 1 the final checkpoint IS the Phase 1 model, so Phase 1 and Phase 2 test
results can be identical for that seed.

(v4 notes below are retained)
=============================================================================

CHANGES FROM v3 (all approved):

FIX 5 — UPDATED FOR THE HETEROGRAPH DATASET / ENCODER / DECODER / WRAPPER
/ TRAINING STRATEGY / HOSPITAL-SCALE REWRITE.

  The dataset (patient_graph_v4.py), encoder (patient_graph_encoder_v5.py),
  decoder (patient_hospital_decoder_v5.py), wrapper
  (patient_med_recommender_v4.py), training strategy
  (patient_training_strategy_v5.py), and hospital-scale metrics
  (compute_hospital_scale_v4.py) all moved forward together as part of
  the heterograph rewrite. Every call site in this file that touched any
  of their signatures was re-checked against the ACTUAL current source
  of each file (via AST parsing, not memory) before being updated:

  (a) NEW PRECOMPUTATION CALLS (Step 3b). `PatientGraphDataset.__init__`
      now REQUIRES three arguments that didn't exist in v3:
      `hospital_pmi_diag`, `hospital_pmi_proc` (hospital-local NPMI,
      blended with global NPMI inside the dataset), and
      `ontology_cond_probs` (conditional-probability weights for both
      the proc and the new diag-category ontology edges). Added calls to
      `build_hospital_pmi(..., node_type='diag')`,
      `build_hospital_pmi(..., node_type='proc')`, and
      `build_ontology_conditional_probs(...)` alongside the existing
      precomputation calls, and threaded all three into every
      `PatientGraphDataset(...)` construction in Step 4 (train/val/test,
      all hospitals).

  (b) NEW `diag_cat` VOCAB (Step 3a + Step 6). `build_diag_proc_vocab`
      now also populates `vocab['diag_cat']` (the ICD9-category ontology
      level backing the new `diag_cat` node type), and
      `MedRecommenderPerHosp.__init__` now requires
      `diag_cat_vocab_size` (there is no default -- omitting it raises
      `TypeError`). Added `diag_cat_vocab_size = len(vocab['diag_cat'])
      + 1` next to the existing vocab-size prints, and passed it into
      the `MedRecommenderPerHosp(...)` call.

  (c) SHARED `TIME2VEC_DIM` CONSTANT (Step 3a/4/6). The encoder's
      Time2Vec projection layer and the dataset's Time2Vec feature
      computation must agree on a dimension, or the two would silently
      drift apart if either default ever changed independently (both
      currently default to 8, but nothing enforced they'd STAY equal).
      Added a single local `TIME2VEC_DIM = 8` constant, passed
      explicitly to both every `PatientGraphDataset(...)` call and the
      `MedRecommenderPerHosp(...)` call, so they can never disagree.

  (d) BATCH UNPACKING IN `evaluate_checkpoint` (Step 8, called directly
      by this file, not by `train_model`). `patient_graph_v4.py`'s
      `collate_batch` now returns 4 fields
      `(g, labels, hids, indices)`, not the old 20. `evaluate_checkpoint`
      previously read `labels = batch_dev[17]` and `hids =
      batch_dev[18]`; both indices are now wrong (index 17 doesn't exist
      in a 4-tuple -- this would IndexError immediately). Corrected to
      `labels = batch_dev[1]`, `hids = batch_dev[2]`. `model_forward`
      itself (imported from `patient_training_strategy_v5.py`) already
      matches the new `MedRecommenderPerHosp.forward(g, hosp_ids,
      training)` signature -- confirmed via AST against the actual file
      before writing this version -- so no change was needed there.

  (e) IMPORT COMMENTS updated to the current filenames throughout:
      `patient_graph_dataset_v3` -> `patient_graph_v4` (plus the two new
      precompute functions added to the import list);
      `med_recommender_per_hosp_v3` -> `patient_med_recommender_v4`;
      `patient_training_strategy_v4` -> `patient_training_strategy_v5`;
      `compute_hospital_scale_v3` -> `compute_hospital_scale_v4`.

  (f) COMMENT FIX: the note in Step 2 about `combined_full_df` and
      patient-history lookups referenced "patient_graph_dataset_v3.py's
      Change C" -- updated to "patient_graph_v4.py's Change C" (the
      fail-fast behavior itself is unchanged, still carried forward
      exactly as described, only the filename was stale).

CONFIRMS (no change needed, verified against the actual current files
rather than assumed):
  - `evaluate_checkpoint`'s own metric computation (filtering all-zero-
    label patients, `_safe_hosp_id`, per-patient result dict shape) is
    untouched -- none of it depends on batch shape or model signature,
    only on `labels`/`probs`/`hids` after they've already been unpacked.
  - `compute_prauc_by_hospital_scale` / `print_scale_results` call
    signatures are IDENTICAL between v3 and v4 (compute_hospital_scale_v4.py
    made no functional changes, only a docstring reference fix) -- Step 9
    needed no changes at all beyond the import comment.
  - FIX 3 (dead `get_combined_train_df()` removed) and FIX 4
    (`_safe_hosp_id` non-numeric hospital id handling) are both
    unaffected by the heterograph rewrite and preserved exactly as they
    were.

Everything else -- the 2-phase checkpoint/evaluation structure, per-seed
vocab/precomputation rebuilding, PRAUC-by-hospital-scale computation,
JSON/PDF reporting -- is UNCHANGED from v3.
=============================================================================
"""

import os
import json
import time
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, ConcatDataset
from sklearn.metrics import (
    f1_score,
    jaccard_score,
    average_precision_score,
)
from fpdf import FPDF

# Import current pipeline modules
#from patient_graph_construction_v5 import (
#    PatientGraphDataset,
#    collate_batch,
#    build_diag_proc_vocab,
#    build_global_pmi,
#    build_hospital_pmi,
#    build_global_idf,
#    build_hospital_stats,
#    build_patient_history,
#    build_ontology_conditional_probs,
#    build_med_cooccurrence,              # NEW (MAIN-R2)
#)
#from med_recommender_per_hosp_v5 import MedRecommenderPerHosp
#from training_strategy_v6 import train_model, move_batch_to_device, model_forward
#from prauc_by_hospital_scale_v5 import compute_prauc_by_hospital_scale, print_scale_results
#from loss_v5 import build_drug_freq_weights      # NEW (MAIN-A)

# MAIN-A: optional training knobs. The defaults reproduce the previous behaviour.
LOSS_WEIGHTS          = None    # e.g. {'phase1': {'aux': 0.2}, 'phase2': {'aux': 0.1}}  (see train_model)
USE_DRUG_FREQ_WEIGHTS = False   # True -> build_drug_freq_weights(...) is passed to train_model

# MAIN-N1: decoder node-level cross-attention (decoder v7). True = drug tokens attend over the
# patient's diag/proc/visit node embeddings; False = ablation with the single pooled patient
# token (v6 behaviour). The ablation's outputs get the suffix '_noNodeAttn' (never overwrite).
USE_NODE_ATTENTION    = True
CROSS_NODE_TYPES      = ('diag', 'proc', 'visit')


# =============================================================================
# HELPER: TEST EVALUATION (single checkpoint)
# FIX 4 (carried over, unchanged): non-numeric hospital id cast handled safely.
# FIX 5d: batch unpacking corrected for the 4-field collate_batch output.
# =============================================================================

def _safe_hosp_id(hid):
    """
    Best-effort integer cast for a JSON-friendly per-patient hospital id.
    Hospital ids are not guaranteed to be numeric-castable (e.g. an
    alphanumeric hospital code) -- falls back to the original string
    (still JSON-serializable) instead of raising, so a single non-numeric
    id can't crash the whole evaluation run.
    """
    try:
        return int(hid)
    except (TypeError, ValueError):
        return str(hid)


def evaluate_checkpoint(
    model,
    checkpoint_path,
    test_loader,
    device,
    phase_label,
    seed,
):
    """
    Loads a checkpoint and runs full test evaluation.

    Returns
    -------
    seed_patient_results : dict   per-patient metrics
    seed_metrics         : dict   {F1, Jaccard, PRAUC}
    filtered_hids        : np.array
    probs                : np.array  [N, M]
    labels               : np.array  [N, M]
    prior_drug_masks     : np.array  [N, M]  (MAIN-R1) 1 = drug given in an earlier visit
    prev_meds            : np.array  [N, M]  (MAIN-R1) last past visit's medications
    All seven are row-aligned and filtered by the same all-zero-label mask.
    """
    print(f"\n  Loading checkpoint: {checkpoint_path}")
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    all_probs  = []
    all_labels = []
    all_hids   = []
    all_prior  = []     # MAIN-R1
    all_prev   = []     # MAIN-R1

    with torch.no_grad():
        for batch in test_loader:
            batch_dev = move_batch_to_device(batch, device)
            # MAIN-R1: collate_batch returns the 5-tuple
            # (g, labels, prev_meds, hids, indices).
            # NOTE: hids moved from index 2 to index 3 -- index 2 is now the
            # prev_meds TENSOR.
            labels    = batch_dev[1]    # y_true
            prev_meds = batch_dev[2]    # last past visit's medications
            hids      = batch_dev[3]    # hospital ids

            # Forward (model.eval() was set above); model_forward passes prev_med
            probs, logits, _, _ = model_forward(model, batch_dev)
            # probs already sigmoid from decoder
            # DO NOT apply sigmoid again

            # leak-free "given in any earlier visit" mask, built from the graph
            prior_mask = model.compute_prior_drug_mask(batch_dev[0])

            all_probs.append(probs.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
            all_prior.append(prior_mask.cpu().numpy())
            all_prev.append(prev_meds.cpu().numpy())
            all_hids.extend(hids)

    probs  = np.vstack(all_probs)
    labels = np.vstack(all_labels)
    prior_drug_masks = np.vstack(all_prior)
    prev_meds_arr    = np.vstack(all_prev)

    # Filter out patients with no positive labels (the SAME mask is applied
    # to every row-aligned array)
    mask             = labels.sum(axis=1) > 0
    probs            = probs[mask]
    labels           = labels[mask]
    prior_drug_masks = prior_drug_masks[mask]
    prev_meds_arr    = prev_meds_arr[mask]
    filtered_hids    = np.array(all_hids)[mask]

    # Binarize predictions
    binarized = (probs > PRED_THRESHOLD).astype(int)

    # Per-patient results
    seed_patient_results = {}
    for i in range(probs.shape[0]):
        patient_id = f"{i:010d}"
        seed_patient_results[patient_id] = {
            "model":   "HALHGL",
            "phase":   phase_label,
            "seed":    seed,
            "hos_id":  _safe_hosp_id(filtered_hids[i]),
            "jaccard": float(jaccard_score(
                labels[i], binarized[i], zero_division=0)),
            "f1":      float(f1_score(
                labels[i], binarized[i], zero_division=0)),
            "prauc":   float(average_precision_score(
                labels[i], probs[i])),
        }

    # Aggregate metrics
    seed_metrics = {
        'F1':      f1_score(
            labels, binarized, average='micro', zero_division=0),
        'Jaccard': jaccard_score(
            labels, binarized, average='micro', zero_division=0),
        'PRAUC':   average_precision_score(
            labels, probs, average='micro'),
    }

    print(f"\n  ===== Seed {seed} Test Results — {phase_label} =====")
    print(f"  PRAUC   : {seed_metrics['PRAUC']:.4f}")
    print(f"  F1      : {seed_metrics['F1']:.4f}")
    print(f"  Jaccard : {seed_metrics['Jaccard']:.4f}")
    print("  " + "=" * 38)

    return (seed_patient_results, seed_metrics, filtered_hids, probs, labels,
            prior_drug_masks, prev_meds_arr)


# =============================================================================
# HELPER: CROSS-SEED SUMMARY OF MEDICATION-AWARE SCALE METRICS   (MAIN-B)
# =============================================================================

SCALE_MED_KEYS = ['new_prauc', 'new_f1', 'new_recall', 'composite_gain_over_copy']


def aggregate_scale_medication_metrics(results_json):
    """
    Mean ± std across seeds, per hospital scale, of the new-start metrics and
    the composite gain over the copy-last-visit baseline.

    results_json : results_json_phase1 / results_json_phase2 (keys "seed_<n>",
                   each holding "scale_prauc" from compute_prauc_by_hospital_scale
                   called with prior_drug_masks / prev_meds).
    A seed is skipped for the new_* metrics of a scale when that scale had no
    new-start positives in that seed (new_num_positives == 0), so an empty
    subset's 0.0 does not drag the mean down.

    Returns {scale: {"<key>_mean", "<key>_std", "<key>_num_seeds"}}.
    """
    out = {}
    for scale in ['small', 'medium', 'large']:
        out[scale] = {}
        for key in SCALE_MED_KEYS:
            vals = []
            for seed_key, d in results_json.items():
                if not str(seed_key).startswith('seed_'):
                    continue
                r = d.get('scale_prauc', {}).get(scale, {})
                if key not in r:
                    continue
                if key.startswith('new_') and r.get('new_num_positives', 0) == 0:
                    continue
                vals.append(float(r[key]))
            if vals:
                out[scale][f"{key}_mean"]      = float(np.mean(vals))
                out[scale][f"{key}_std"]       = float(np.std(vals))
                out[scale][f"{key}_num_seeds"] = len(vals)
    return out


def print_scale_medication_summary(summary, phase_label):
    print(f"\n===== Medication-aware scale summary across seeds — {phase_label} =====")
    for scale in ['small', 'medium', 'large']:
        d = summary.get(scale, {})
        if not d:
            print(f"  [{scale.upper()}] (no data)")
            continue
        parts = []
        for key in SCALE_MED_KEYS:
            if f"{key}_mean" in d:
                parts.append(f"{key}: {d[f'{key}_mean']:.4f} ± {d[f'{key}_std']:.4f}"
                             f" (n={d[f'{key}_num_seeds']})")
        print(f"  [{scale.upper()}] " + "  |  ".join(parts))


# =============================================================================
# MAIN
# =============================================================================

def main():

    import warnings
    warnings.filterwarnings(
        "ignore",
        message="No positive class found in y_true",
        category=UserWarning,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # FIX 5c: single shared constant so the dataset's Time2Vec feature
    # width and the encoder's Time2Vec projection layer can never
    # silently drift apart -- passed explicitly to both
    # PatientGraphDataset(...) (Step 4) and MedRecommenderPerHosp(...)
    # (Step 6) below, instead of relying on both defaulting to the same
    # value independently.
    TIME2VEC_DIM = 8

    # MAIN-N1: output-name suffix so an ablation run never overwrites the main run
    run_suffix = "" if USE_NODE_ATTENTION else "_noNodeAttn"

    # ==========================================================
    # LOAD BASE VOCAB (med + hospital only -- GLOBAL, shared across seeds)
    # diag/proc/diag_cat vocabs are built per-seed from that seed's actual
    # training data via build_diag_proc_vocab (see Step 3a below).
    # ==========================================================
    vocab_raw = _safe_load_pickle(VOCAB_PKL)

    base_vocab = {
        'med':      vocab_raw['med_voc'].word2idx,
        'hospital': {},
    }

    med_vocab_size  = len(base_vocab['med'])
    print(f"Medication vocab size: {med_vocab_size}")

    # ==========================================================
    # HOSPITAL INDEX MAPPING
    # `vocab['hospital']` IS the mapping -- it gets passed directly to
    # MedRecommenderPerHosp as `hospital_vocab`, which derives its own
    # internal hosp2idx from it.
    # ==========================================================
    hosp_list     = HOSPITAL_IDS
    num_hospitals = len(hosp_list)

    # MAIN-H: 1-BASED ids (1..H). Id 0 is reserved: it is the padding /
    # unknown row of the encoder's hospital embedding (padding_idx=0) and the
    # dataset's fallback for an unknown hospital. A 0-based mapping would give
    # the first hospital an all-zero, untrained hospital token.
    for h in hosp_list:
        hid_str = str(h)
        if hid_str not in base_vocab['hospital']:
            base_vocab['hospital'][hid_str] = len(base_vocab['hospital']) + 1

    print(f"Number of hospitals  : {num_hospitals}")

    # ==========================================================
    # RESULT STORAGE (2 phases: backbone, hospital adaptation)
    # ==========================================================
    results_json_phase1  = {}
    results_json_phase2  = {}

    overall_metrics_phase1 = []
    overall_metrics_phase2 = []

    # ==========================================================
    # LOOP OVER SEEDS
    # ==========================================================
    for seed in SEEDS:

        print(f"\n==============================")
        print(f"Processing SEED {seed}")
        print(f"==============================")

        # ------------------------------------------------------
        # STEP 1: Load raw dataframes for ALL hospitals
        # (needed for precomputation)
        # ------------------------------------------------------
        print(f"\n  [Seed {seed}] Loading data for all hospitals...")

        train_dfs_per_hosp = {}   # hid → train_df
        val_dfs_per_hosp   = {}
        test_dfs_per_hosp  = {}

        for hid in HOSPITAL_IDS:
            try:
                tr, va, te = load_data(seed, hid)
                train_dfs_per_hosp[hid] = tr
                val_dfs_per_hosp[hid]   = va
                test_dfs_per_hosp[hid]  = te
            except Exception as e:
                print(f"  Skipping hospital {hid} seed {seed}: {e}")
                continue

        if len(train_dfs_per_hosp) == 0:
            print(f"  No data found for seed {seed}. Skipping.")
            continue

        # ------------------------------------------------------
        # STEP 2: Build combined train df for precomputation
        # ------------------------------------------------------
        import pandas as pd

        combined_train_df = pd.concat(
            list(train_dfs_per_hosp.values()),
            ignore_index=True
        )

        # Full df = train + val + test (for patient history lookup).
        # Must include test too: patient_history is looked up by hadm_id
        # inside PatientGraphDataset.__getitem__ to find "where is THIS
        # row in the patient's visit timeline" -- if a test row's own
        # hadm_id isn't in patient_history, that lookup fails (raises,
        # per patient_graph_v4.py's Change C) instead of building the
        # graph from the wrong visit. This does NOT leak test labels or
        # future information into train/val graphs: the truncation
        # `all_visits[:curr_visit_idx + 1]` only ever reveals visits at
        # or before the CURRENT row's own hadm_id, so including test
        # hadm_ids here only lets a test row correctly find itself in
        # the timeline.
        combined_full_df = pd.concat(
            list(train_dfs_per_hosp.values()) +
            list(val_dfs_per_hosp.values()) +
            list(test_dfs_per_hosp.values()),
            ignore_index=True
        )

        # ------------------------------------------------------
        # STEP 3a: BUILD DIAG/PROC/DIAG_CAT VOCAB FOR THIS SEED
        # Built fresh each seed from THIS seed's combined_train_df,
        # carrying over the global 'med'/'hospital' sub-dicts unchanged
        # (shallow copy -- same dict objects, so no accidental divergence
        # between seeds for those two).
        # FIX 5b: build_diag_proc_vocab now also populates
        # vocab['diag_cat'] (the new diagnosis-category ontology level).
        # ------------------------------------------------------
        print(f"\n  [Seed {seed}] Building diag/proc/diag_cat vocab...")
        vocab = dict(base_vocab)   # shallow copy: shares 'med'/'hospital' refs
        vocab, max_codes_per_diag = build_diag_proc_vocab(
            combined_train_df, vocab
        )

        diag_code_vocab_size = len(vocab['diag_code']) + 1
        diag_cat_vocab_size  = len(vocab['diag_cat']) + 1   # NEW (FIX 5b)
        proc_vocab_size      = len(vocab['proc_text']) + 1

        print(f"    Diag code vocab size : {diag_code_vocab_size}")
        print(f"    Diag category vocab size : {diag_cat_vocab_size}")
        print(f"    Proc text vocab size : {proc_vocab_size}")
        print(f"    Max codes per diag   : {max_codes_per_diag}")

        # ------------------------------------------------------
        # STEP 3b: PRECOMPUTATION (once per seed)
        # All precomputed on combined training data, keyed on
        # vocab['diag_group'] / vocab['proc_path'] built in Step 3a.
        # FIX 5a: added build_hospital_pmi (diag + proc) and
        # build_ontology_conditional_probs, both REQUIRED (no default)
        # by PatientGraphDataset.__init__ as of the heterograph rewrite.
        # ------------------------------------------------------
        print(f"\n  [Seed {seed}] Precomputing corpus statistics...")

        print("    Building global PMI (diag)...")
        global_pmi_diag = build_global_pmi(
            combined_train_df, vocab, node_type='diag'
        )

        print("    Building global PMI (proc)...")
        global_pmi_proc = build_global_pmi(
            combined_train_df, vocab, node_type='proc'
        )

        print("    Building hospital-local PMI (diag)...")           # NEW
        hospital_pmi_diag = build_hospital_pmi(
            combined_train_df, vocab, node_type='diag'
        )

        print("    Building hospital-local PMI (proc)...")           # NEW
        hospital_pmi_proc = build_hospital_pmi(
            combined_train_df, vocab, node_type='proc'
        )

        # MAIN-R2: med_size so the medication statistics cover exactly the
        # label's id range 0..MED_SIZE-1
        print("    Building global IDF (diag/proc/med)...")
        global_idf = build_global_idf(
            combined_train_df, vocab, med_size=med_vocab_size
        )

        print("    Building hospital stats (incl. per-hospital med prevalence)...")
        hospital_stats = build_hospital_stats(
            combined_train_df, vocab, med_size=med_vocab_size
        )

        print("    Building patient history...")
        patient_history = build_patient_history(combined_full_df)
        PatientGraphDataset.clear_history_cache()   # drop previous seed's cached df

        print("    Building ontology conditional probabilities...")  # NEW
        ontology_cond_probs = build_ontology_conditional_probs(
            combined_train_df, vocab
        )

        print("    Building medication co-occurrence counts...")      # NEW (MAIN-R2)
        med_cooc = build_med_cooccurrence(
            combined_train_df, vocab, med_size=med_vocab_size
        )

        print(f"  Precomputation complete. ✅")

        # ------------------------------------------------------
        # STEP 4: BUILD DATASETS
        # Passes max_codes_per_diag (from Step 3a) so train/val/test all
        # pad diag secondary-code tensors to the same width within this
        # seed. FIX 5a: also passes hospital_pmi_diag/proc and
        # ontology_cond_probs, now required. FIX 5c: also passes the
        # shared TIME2VEC_DIM so the dataset and encoder agree.
        # ------------------------------------------------------
        train_ds = []
        val_ds   = []
        test_ds  = []

        for hid in HOSPITAL_IDS:
            if hid not in train_dfs_per_hosp:
                continue

            tr = train_dfs_per_hosp[hid]
            va = val_dfs_per_hosp[hid]
            te = test_dfs_per_hosp[hid]

            train_ds.append(PatientGraphDataset(
                dataframe            = tr,
                vocab                = vocab,
                med_size             = med_vocab_size,
                hospital_id          = hid,
                global_pmi_diag      = global_pmi_diag,
                global_pmi_proc      = global_pmi_proc,
                hospital_pmi_diag    = hospital_pmi_diag,
                hospital_pmi_proc    = hospital_pmi_proc,
                global_idf           = global_idf,
                hospital_stats       = hospital_stats,
                patient_history      = patient_history,
                ontology_cond_probs  = ontology_cond_probs,
                med_cooc             = med_cooc,
                max_codes_per_diag   = max_codes_per_diag,
                time2vec_dim         = TIME2VEC_DIM,
                # MAIN-R3: TRAIN only -- leave-one-out removes the sample's own label
                # from the medication statistics (computed on combined_train_df)
                loo_stats            = True,
                history_df           = combined_full_df,   # MAIN-C: all-split history
            ))

            val_ds.append(PatientGraphDataset(
                dataframe            = va,
                vocab                = vocab,
                med_size             = med_vocab_size,
                hospital_id          = hid,
                global_pmi_diag      = global_pmi_diag,
                global_pmi_proc      = global_pmi_proc,
                hospital_pmi_diag    = hospital_pmi_diag,
                hospital_pmi_proc    = hospital_pmi_proc,
                global_idf           = global_idf,
                hospital_stats       = hospital_stats,
                patient_history      = patient_history,
                ontology_cond_probs  = ontology_cond_probs,
                med_cooc             = med_cooc,
                max_codes_per_diag   = max_codes_per_diag,
                time2vec_dim         = TIME2VEC_DIM,
                loo_stats            = False,
                history_df           = combined_full_df,   # MAIN-C: all-split history
            ))

            test_ds.append(PatientGraphDataset(
                dataframe            = te,
                vocab                = vocab,
                med_size             = med_vocab_size,
                hospital_id          = hid,
                global_pmi_diag      = global_pmi_diag,
                global_pmi_proc      = global_pmi_proc,
                hospital_pmi_diag    = hospital_pmi_diag,
                hospital_pmi_proc    = hospital_pmi_proc,
                global_idf           = global_idf,
                hospital_stats       = hospital_stats,
                patient_history      = patient_history,
                ontology_cond_probs  = ontology_cond_probs,
                med_cooc             = med_cooc,
                max_codes_per_diag   = max_codes_per_diag,
                time2vec_dim         = TIME2VEC_DIM,
                loo_stats            = False,
                history_df           = combined_full_df,   # MAIN-C: all-split history
            ))

        if len(train_ds) == 0:
            print(f"  No datasets built for seed {seed}. Skipping.")
            continue

        # ------------------------------------------------------
        # STEP 5: BUILD DATALOADERS
        # (unchanged -- collate_batch's return shape changed, but that's
        # transparent to DataLoader construction itself; only consumers
        # of the batch, e.g. evaluate_checkpoint above and train_model's
        # internals, needed updating)
        # ------------------------------------------------------
        train_loader = DataLoader(
            ConcatDataset(train_ds),
            batch_size  = BATCH_SIZE,
            shuffle     = True,      # shuffle for training
            collate_fn  = collate_batch,
        )

        val_loader = DataLoader(
            ConcatDataset(val_ds),
            batch_size  = BATCH_SIZE,
            shuffle     = False,
            collate_fn  = collate_batch,
        )

        test_loader = DataLoader(
            ConcatDataset(test_ds),
            batch_size  = BATCH_SIZE,
            shuffle     = False,
            collate_fn  = collate_batch,
        )

        # ------------------------------------------------------
        # STEP 6: BUILD MODEL
        # FIX 5b: diag_cat_vocab_size now required (no default).
        # FIX 5c: time2vec_dim passed explicitly, same TIME2VEC_DIM
        # constant used for every PatientGraphDataset above.
        # ------------------------------------------------------
        model = MedRecommenderPerHosp(
            diag_code_vocab_size   = diag_code_vocab_size,
            diag_cat_vocab_size    = diag_cat_vocab_size,
            proc_vocab_size        = proc_vocab_size,
            med_vocab_size         = med_vocab_size,
            hospital_vocab         = vocab['hospital'],
            d_model                = NODE_EMB_DIM,       # use existing constant
            num_rgat_layers        = GAT_LAYERS,         # use existing constant
            num_rgat_heads         = GAT_HEADS,          # use existing constant
            num_tree_passes        = 2,
            num_transformer_heads  = GAT_HEADS,
            num_transformer_layers = TRANS_LAYERS,
            num_cross_attn_heads   = GAT_HEADS,
            time2vec_dim           = TIME2VEC_DIM,
            num_decoder_heads      = GAT_HEADS,
            num_decoder_layers     = TRANS_LAYERS,
            num_experts            = 4,
            adapter_rank           = None,
            dropout                = DROPOUT,
            use_node_attention     = USE_NODE_ATTENTION,   # MAIN-N1
            cross_node_types       = CROSS_NODE_TYPES,     # MAIN-N1
        ).to(device)

        # Initialize decoder corpus statistics
        print(f"\n  [Seed {seed}] Initializing corpus statistics in decoder...")
        model.initialize_corpus_stats(combined_train_df, vocab)
        
        
        
        
        

        
        
        
        # ------------------------------------------------------
        # STEP 7: TRAINING (2 phases)
        # ------------------------------------------------------
        ckpt_phase1 = f"model_phase1_seed_{seed}{run_suffix}.pt"   # backbone (global)
        ckpt_phase2 = f"model_best_seed_{seed}{run_suffix}.pt"     # hospital-adapted (final)

        # MAIN-A: optional per-drug frequency weights (None = previous behaviour)
        drug_freq_weights = None
        if USE_DRUG_FREQ_WEIGHTS:
            drug_freq_weights = build_drug_freq_weights(
                combined_train_df, vocab, med_vocab_size, device
            )

        print(f"\n  [Seed {seed}] Starting 2-phase training...")
        train_losses, val_praucs = train_model(
            model                   = model,
            train_loader            = train_loader,
            val_loader              = val_loader,
            device                  = device,
            epochs                  = EPOCHS,
            patience                = PATIENCE,
            checkpoint_path         = ckpt_phase2,
            checkpoint_path_phase1  = ckpt_phase1,
            loss_weights            = LOSS_WEIGHTS,         # MAIN-A (None = defaults)
            drug_freq_weights       = drug_freq_weights,    # MAIN-A (None = off)
        )

        # ------------------------------------------------------
        # STEP 8: TEST EVALUATION (both phases)
        # ------------------------------------------------------

        # ---- Phase 1 evaluation (global backbone) ----
        (p1_results, p1_metrics, p1_hids, p1_probs, p1_labels,
         p1_prior, p1_prev) = \
            evaluate_checkpoint(
                model          = model,
                checkpoint_path= ckpt_phase1,
                test_loader    = test_loader,
                device         = device,
                phase_label    = "Phase1_GlobalBackbone",
                seed           = seed,
            )

        # ---- Phase 2 evaluation (hospital adaptation, FINAL) ----
        (p2_results, p2_metrics, p2_hids, p2_probs, p2_labels,
         p2_prior, p2_prev) = \
            evaluate_checkpoint(
                model          = model,
                checkpoint_path= ckpt_phase2,
                test_loader    = test_loader,
                device         = device,
                phase_label    = "Phase2_HospitalAdaptation",
                seed           = seed,
            )

        
        
        
        
        
        
        
        
        
        
        
        
        
        
        # ------------------------------------------------------
        # STEP 9: PRAUC BY HOSPITAL SCALE
        # MAIN-R4: also passes prior_drug_masks / prev_meds (optional args of
        # prauc_by_hospital_scale_v5.py) for the continuation / new-start
        # breakdown and the copy-last-visit baseline. Without them the output
        # is the same as before.
        # ------------------------------------------------------
        scale_prauc_p2 = compute_prauc_by_hospital_scale(
            p2_hids, p2_probs, p2_labels, DATA_DIR,
            prior_drug_masks = p2_prior,
            prev_meds        = p2_prev,
        )

        print(f"\n  ===== Seed {seed} PRAUC by Hospital Scale "
              f"(Phase 2 — Hospital Adaptation) =====")
        print_scale_results(scale_prauc_p2, "Phase2_HospitalAdaptation", seed)

        # Also compute for Phase 1 (backbone) for comparison
        scale_prauc_p1 = compute_prauc_by_hospital_scale(
            p1_hids, p1_probs, p1_labels, DATA_DIR,
            prior_drug_masks = p1_prior,
            prev_meds        = p1_prev,
        )

        print(f"\n  ===== Seed {seed} PRAUC by Hospital Scale "
              f"(Phase 1 — Global Backbone) =====")
        print_scale_results(scale_prauc_p1, "Phase1_GlobalBackbone", seed)

        # ------------------------------------------------------
        # STEP 10: STORE RESULTS
        # ------------------------------------------------------
        overall_metrics_phase1.append(p1_metrics)
        overall_metrics_phase2.append(p2_metrics)

        results_json_phase1[f"seed_{seed}"] = {
            "patients":   p1_results,
            "metrics":    p1_metrics,
            "scale_prauc": scale_prauc_p1,
        }

        results_json_phase2[f"seed_{seed}"] = {
            "patients":   p2_results,
            "metrics":    p2_metrics,
            "scale_prauc": scale_prauc_p2,
        }

    
    
    
    
    
    
    
    
    
    
    
    
    # ==========================================================
    # MEAN ± STD ACROSS SEEDS (both phases)
    # ==========================================================

    def compute_mean_std(metrics_list):
        if not metrics_list:
            return {}
        result = {}
        for metric in metrics_list[0].keys():
            values = [m[metric] for m in metrics_list]
            result[f"{metric}_mean"] = float(np.mean(values))
            result[f"{metric}_std"]  = float(np.std(values))
        return result

    mean_std_p1 = compute_mean_std(overall_metrics_phase1)
    mean_std_p2 = compute_mean_std(overall_metrics_phase2)

    print("\n===== HALHGL Phase 1 (Global Backbone) =====")
    for k, v in mean_std_p1.items():
        if '_mean' in k:
            metric = k.replace('_mean', '')
            print(f"{metric}: {v:.4f} ± {mean_std_p1[f'{metric}_std']:.4f}")

    print("\n===== HALHGL Phase 2 (Hospital Adaptation) =====")
    for k, v in mean_std_p2.items():
        if '_mean' in k:
            metric = k.replace('_mean', '')
            print(f"{metric}: {v:.4f} ± {mean_std_p2[f'{metric}_std']:.4f}")

    # MAIN-B: medication-aware scale summary across seeds
    scale_med_summary_p1 = aggregate_scale_medication_metrics(results_json_phase1)
    scale_med_summary_p2 = aggregate_scale_medication_metrics(results_json_phase2)
    print_scale_medication_summary(scale_med_summary_p1, "Phase 1 (Global Backbone)")
    print_scale_medication_summary(scale_med_summary_p2, "Phase 2 (Hospital Adaptation)")

    # ==========================================================
    # SAVE JSON FILES (2 phases)
    # ==========================================================
    results_json_phase1["overall_mean_std"] = mean_std_p1
    results_json_phase2["overall_mean_std"] = mean_std_p2
    results_json_phase1["scale_medication_summary"] = scale_med_summary_p1    # MAIN-B
    results_json_phase2["scale_medication_summary"] = scale_med_summary_p2    # MAIN-B
    run_config = {                                                            # MAIN-N1
        "use_node_attention": bool(USE_NODE_ATTENTION),
        "cross_node_types":   list(CROSS_NODE_TYPES),
    }
    results_json_phase1["run_config"] = run_config
    results_json_phase2["run_config"] = run_config

    for fname, data in [
        (f"HALHGL_phase1{run_suffix}.json", results_json_phase1),
        (f"HALHGL_phase2{run_suffix}.json", results_json_phase2),
    ]:
        with open(fname, "w") as f:
            json.dump(data, f, indent=2)
        print(f"Saved → {fname}")

    # ==========================================================
    # PDF REPORT (both phases)
    # ==========================================================
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", 'B', 14)
    pdf.cell(0, 10,
             "A Hospital-Adaptive Longitudinal Heterogeneous Graph Learning Framework",
             ln=True)
    pdf.cell(0, 10,
             "for Multi-Center Medication Recommendation (HALHGL)", ln=True)
    pdf.ln(5)

    for phase_label, mean_std in [
        ("Phase 1 - Global Backbone",       mean_std_p1),
        ("Phase 2 - Hospital Adaptation",   mean_std_p2),
    ]:
        pdf.set_font("Arial", 'B', 11)
        pdf.cell(0, 10, f"HALHGL {phase_label}:", ln=True)
        pdf.set_font("Arial", 'I', 10)
        for k, v in mean_std.items():
            if '_mean' in k:
                metric = k.replace('_mean', '')
                std    = mean_std[f'{metric}_std']
                pdf.cell(0, 8, f"  {metric}: {v:.4f} ± {std:.4f}", ln=True)
        pdf.ln(3)

    pdf.output(f"HALHGL{run_suffix}.pdf")
    print(f"Saved → HALHGL{run_suffix}.pdf")


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    main()

############ New Longitudinal based MAIN: Runs per-seed (2-phase, v5.1 — medication-aware, node-level cross-attention)
########################################################
########################################################
########################################################
