# cfq -- counterfactual quenching attribution (JAX)

Layout: `cfq/synthetic.py` (toy SAM with exact counterfactual truth), `cfq/model.py` (tree-recurrent GNN +
ensembles), `cfq/evaluation.py` (metrics, baselines, MC truth), `cfq/data_camels.py` (UNVALIDATED CAMELS interface),
`experiments/run_synthetic.py`, `tests/`, `PAPER_PLAN.md`, `results/`.

    pip install jax jaxlib optax scikit-learn numpy scipy pytest
    python -m pytest -q tests
    python experiments/run_synthetic.py --boxes 300 --halos 150 --members 4 --epochs 25 --out results/synthetic_main.json

Status: pipeline validated on synthetic data only. No real-CAMELS results exist yet.
