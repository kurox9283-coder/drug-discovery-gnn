import inspect
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import streamlit as st
from rdkit import Chem
from rdkit.Chem import Draw

from src import inference as I
from src.config import RESULTS
from src.models import LABELS

st.set_page_config(page_title="DrugNet: candidate screening", page_icon=None, layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Serif:wght@500;600&display=swap');
html, body, [class*="css"] { font-family: 'IBM Plex Sans', system-ui, sans-serif; }
h1, h2, h3 { font-family: 'IBM Plex Serif', Georgia, serif; letter-spacing: -0.01em; }
h1 { font-size: 2.1rem; margin-bottom: 0.1rem; }
.sub { color: #4a5a66; margin-bottom: 1.2rem; max-width: 62ch; }
.note { border-left: 3px solid #B7791F; padding: 0.5rem 0.9rem; background: #FBF4E6; color: #5b4310; border-radius: 2px; }
.stat { font-size: 1.7rem; font-weight: 600; line-height: 1.1; }
.statlabel { color: #4a5a66; font-size: 0.85rem; }
</style>
""", unsafe_allow_html=True)


def stretch(fn):
    """Works on old and new Streamlit versions (width='stretch' vs use_container_width)."""
    return {"width": "stretch"} if "width" in inspect.signature(fn).parameters else {"use_container_width": True}


@st.cache_resource(show_spinner=False)
def get_bundle(key):
    return I.Bundle(key)


EXAMPLES = """gefitinib\tCOc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1
erlotinib\tCOCCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC
imatinib\tCc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1
dasatinib\tCc1nc(Nc2ncc(C(=O)Nc3c(C)cccc3Cl)s2)cc(N2CCN(CCO)CC2)n1
roscovitine\tCCC(CO)Nc1nc(NCc2ccccc2)c2ncn(C(C)C)c2n1
aspirin\tCC(=O)Oc1ccccc1C(=O)O
caffeine\tCn1cnc2c1c(=O)n(C)c(=O)n2C
paracetamol\tCC(=O)Nc1ccc(O)cc1"""


def parse_text(text):
    names, smiles = [], []
    for i, line in enumerate(text.strip().splitlines()):
        parts = line.replace(",", "\t").split()
        if not parts:
            continue
        if len(parts) == 1:
            names.append(f"cand_{i + 1}"); smiles.append(parts[0])
        else:   # "name SMILES"  or  "SMILES name": the SMILES is the token RDKit can parse
            a, b = parts[0], parts[1]
            if Chem.MolFromSmiles(b) is not None and Chem.MolFromSmiles(a) is None:
                names.append(a); smiles.append(b)
            elif Chem.MolFromSmiles(a) is not None and Chem.MolFromSmiles(b) is None:
                names.append(b); smiles.append(a)
            else:
                names.append(a); smiles.append(b)
    return names, smiles


bundles = I.list_bundles()
bio = {k: v for k, v in bundles.items() if v["kind"] == "chembl"}
tox = {k: v for k, v in bundles.items() if v["kind"] == "tox21"}

st.title("DrugNet")
st.markdown('<div class="sub">Neural-network screening of candidate molecules. Paste structures, '
            'get a ranked shortlist with the evidence for how far each prediction can be trusted.</div>',
            unsafe_allow_html=True)

if not bundles:
    st.error("No trained models found in models/. Train one first, for example: "
             "`python -m src.train --dataset ABL1 --fast`")
    st.stop()

tab_screen, tab_perf, tab_about = st.tabs(["Screen candidates", "Model performance", "About and limits"])

# ------------------------------------------------------------------ sidebar --
with st.sidebar:
    st.header("Models")
    bio_key = bio_model = tox_key = tox_model = None
    if bio:
        bio_key = st.selectbox("Bioactivity target", list(bio), format_func=lambda k: bio[k]["dataset"] + f" ({bio[k]['task']})")
        meta = bio[bio_key]
        metric = "rmse" if meta["task"] == "regression" else "roc_auc"
        best = (min if metric == "rmse" else max)(meta["models"], key=lambda m: meta["models"][m]["scaffold_test"][metric])
        order = list(meta["models"])
        bio_model = st.selectbox("Architecture", order, index=order.index(best), format_func=lambda m: LABELS[m])
        sc = meta["models"][bio_model]["scaffold_test"]
        st.caption("Held-out scaffold-split test set: " + ", ".join(f"{k} {v:.2f}" for k, v in sc.items()))
    if tox:
        use_tox = st.toggle("Add toxicity screening (Tox21)", value=True)
        if use_tox:
            tox_key = st.selectbox("Toxicity model set", list(tox))
            tmeta = tox[tox_key]
            torder = list(tmeta["models"])
            tbest = max(torder, key=lambda m: tmeta["models"][m]["scaffold_test"]["roc_auc"])
            tox_model = st.selectbox("Toxicity architecture", torder, index=torder.index(tbest), format_func=lambda m: LABELS[m])
    
with tab_screen:
    left, right = st.columns([3, 2], gap="large")
    with left:
        if "text" not in st.session_state:
            st.session_state.text = ""
        st.session_state.text = st.text_area("Candidate structures (SMILES, optionally with a name; one per line)",
                                             value=st.session_state.text, height=210,
                                             placeholder="gefitinib  COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1")
        c1, c2 = st.columns([1, 1])
        if c1.button("Load example molecules", **stretch(st.button)):
            st.session_state.text = EXAMPLES.replace("\t", "  ")
            st.rerun()
        up = st.file_uploader("or upload a CSV with a `smiles` column (and optional `name`)", type="csv")
    with right:
        st.markdown('<div class="note">Computational prioritisation only. A high score is not evidence that a '
                    'molecule is effective or safe: it must be confirmed experimentally.</div>', unsafe_allow_html=True)
        st.write("")
        st.markdown("**How the score is built**")
        st.write("Each candidate is cleaned (largest fragment, neutralised), converted to the representation the "
                 "chosen network uses, and scored. The domain column compares it to the molecules the model was "
                 "trained on: predictions for dissimilar molecules are extrapolations.")

    run = st.button("Rank candidates", type="primary")
    if run:
        names, smiles = parse_text(st.session_state.text)
        if up is not None:
            try:
                up_df = pd.read_csv(up)
                col = next(c for c in up_df.columns if c.lower() == "smiles")
                ncol = next((c for c in up_df.columns if c.lower() == "name"), None)
                smiles += up_df[col].astype(str).tolist()
                names += (up_df[ncol].astype(str).tolist() if ncol else [f"csv_{i + 1}" for i in range(len(up_df))])
            except StopIteration:
                st.error("The CSV needs a column named `smiles`.")
        if not smiles:
            st.warning("Add at least one structure.")
        elif len(smiles) > 5000:
            st.warning("Please screen at most 5000 molecules at a time.")
        else:
            with st.spinner("Scoring candidates"):
                df, invalid = I.screen(smiles, names, bio_key, bio_model, tox_key, tox_model)
            st.session_state.result = (df, invalid)

    if "result" in st.session_state:
        df, invalid = st.session_state.result
        if df.empty:
            st.error("None of the inputs could be parsed as molecules.")
        else:
            n_in = int((df["domain"] == "In domain").sum()) if "domain" in df else 0
            m1, m2, m3 = st.columns(3)
            for col, val, lab in ((m1, len(df), "valid molecules ranked"), (m2, len(invalid), "inputs rejected (invalid SMILES)"),
                                  (m3, n_in, "inside the model's domain")):
                col.markdown(f'<div class="stat">{val}</div><div class="statlabel">{lab}</div>', unsafe_allow_html=True)
            st.write("")
            cfg = {}
            for c in ("P(active)", "toxicity_risk", "combined_score", "similarity_to_actives"):
                if c in df:
                    cfg[c] = st.column_config.ProgressColumn(c, min_value=0.0, max_value=1.0, format="%.2f")
            st.dataframe(df, hide_index=True, column_config=cfg, **stretch(st.dataframe))
            st.download_button("Download ranking (CSV)", df.to_csv(index=False).encode(), "drugnet_ranking.csv", "text/csv")
            if "domain" in df and (df["domain"] == "Outside domain").any():
                st.info("Some candidates are chemically far from the training molecules (outside domain). "
                        "Treat their scores as low-confidence.")
            top = df.head(6)
            mols = [Chem.MolFromSmiles(s) for s in top.smiles]
            legends = [f"#{r} {n}" for r, n in zip(top["rank"], top["name"])]
            st.subheader("Top candidates")
            st.image(Draw.MolsToGridImage(mols, molsPerRow=3, subImgSize=(300, 230), legends=legends))
        if invalid:
            with st.expander(f"{len(invalid)} rejected input(s)"):
                st.write(pd.DataFrame(invalid, columns=["name", "input"]))

with tab_perf:
    st.subheader("How well do the networks generalise?")
    st.write("Models are evaluated on a **random** split (test molecules resemble the training set) and a "
             "**scaffold** split (test molecules have ring systems never seen in training). The gap between the "
             "two shows how much a random split overstates real performance.")
    files = sorted(RESULTS.glob("*_metrics.csv"))
    if not files:
        st.info("No benchmark results yet. Run `python -m src.train --dataset ABL1`.")
    for f in files:
        res = pd.read_csv(f)
        name, task = res.dataset[0], res.task[0]
        st.markdown(f"#### {name} ({task})")
        metric_cols = [c for c in res.columns if c in ("roc_auc", "pr_auc", "accuracy", "precision_top10pct", "rmse", "r2", "spearman")]
        agg = res.groupby(["split", "model"])[metric_cols + ["train_seconds"]].mean().round(3).reset_index()
        agg["model"] = agg["model"].map(LABELS)
        st.dataframe(agg, hide_index=True, **stretch(st.dataframe))
        imgs = [p for p in (RESULTS / f"{name}_{task}_generalization_gap.png", RESULTS / f"{name}_{task}_roc.png") if p.exists()]
        if imgs:
            cols = st.columns(len(imgs))
            for c, p in zip(cols, imgs):
                c.image(str(p))

# -------------------------------------------------------------------- about --
with tab_about:
    st.subheader("What this system does")
    st.write("DrugNet supports early-stage screening. It learns structure-activity relationships from labelled "
             "molecules (ChEMBL bioactivity, Tox21 toxicity) and uses them to prioritise new candidates for "
             "experimental follow-up.")
    st.markdown("""
**Pipeline.** data collection, preprocessing, molecular representation, model training, validation, ranking.

**Representations and models.** ECFP4 fingerprints feed a random-forest baseline and a deep neural network; molecular graphs feed a graph convolutional network; SMILES strings feed a bidirectional GRU.

**Validation.** Random and scaffold splits, plus a temporal split for ChEMBL targets. Metrics: ROC-AUC, PR-AUC, accuracy, hit rate in the top 10 percent (classification) and RMSE, R squared, Spearman (regression). Class imbalance is handled with weighted losses.

**Combined score.** When toxicity screening is on, `combined_score = P(active) x (1 - toxicity risk)`, where toxicity risk is the highest predicted probability over the 12 Tox21 assays. It is a transparent heuristic for ordering candidates, not a validated safety model.
""")
    st.subheader("Limits Stated After The Training")
    st.markdown("""
- Models only know the chemistry they were trained on. The **domain** column flags molecules far from the training data.
- Labels come from heterogeneous literature assays; "active" means pChEMBL of at least 6.5.
- Performance on scaffold and temporal splits is lower than on random splits. Quote the lower numbers.
- Predictions support prioritisation; they do not replace experiments.
""")
