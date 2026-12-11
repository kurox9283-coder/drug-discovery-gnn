#!/bin/sh
# Train + benchmark everything, then start the web app (macOS/Linux).
python -m src.train --dataset ABL1 --splits random scaffold temporal --seeds 3
python -m src.train --dataset CDK2 --splits random scaffold temporal --seeds 3
python -m src.train --dataset JAK1 --splits random scaffold temporal
python -m src.train --dataset EGFR --splits random scaffold temporal
python -m src.train --dataset TOX21 --splits random scaffold
streamlit run app/streamlit_app.py
