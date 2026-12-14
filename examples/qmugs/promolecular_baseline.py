###########################################################################################
# Promolecular (SAD) baseline of a density matrix dataset in the QMugs layout (QMugs or MD17 ethanol)
#
# The stored promolecular matrix is scored as if it were a prediction, with the per-conformer
# metric and downstream methods of QMugsInference called unchanged (_update_streaming_metric_state,
# run_downstream_calculations, _finalize_streaming_metric_state), so every number has the same
# definition as in an inference run. The true total density is the stored delta target plus the
# stored promolecular upper triangle, as in QMugsInference._reconstruct_total_density_if_delta.
# The test subset follows qmugs_densmat_inference.py: all test conformers for perc_downsample 1,
# otherwise np.random.default_rng(0).choice without replacement, sorted.
# Moved here unchanged from examples/md17_densmat/utils/ on 2026-11-19; its first use was the MD17
# baseline, wrapper examples/md17_densmat/scripts/dcc/md17_promolecular_dcc.sh.
#
# Run with the HydraGNN environment, for example:
#   python examples/qmugs/promolecular_baseline.py --model_config <run dir>/config.json --log_dir ... --perc_downsample 0.1 --run_downstream
###########################################################################################

import os, sys, json
import logging
import argparse

import numpy as np
import torch
import psi4
from torch_geometric.loader import DataLoader
from hydragnn.utils.datasets.pickledataset import SimplePickleDataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qmugs import QMugsInference

CRITERIONS = ['mse', 'mae', 'smooth_l1', 'rmse']
# downstream settings of examples/md17_densmat/scripts/dcc/md17_schur_inference_dcc.sh and md17_inference_dcc.sh
DOWNSTREAM_SETTINGS = {
    'electron_density_method': 'cubeprop',
    'cubeprop_grid_spacing': None,
    'cubeprop_num_grid_points': None,
    'manual_density_padding_angstrom': 3.0,
    'manual_density_spacing_angstrom': None,
    'manual_density_num_grid_points': 100,
    'manual_density_block_size': 2000,
}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--basedir', type=str, default='/work/xw262/md17/MD17ethanol_pbe_def2svp_delta_uptr_overlap.pickle')
    parser.add_argument('--qmugs_data_dir', type=str, default='/work/xw262/md17')
    parser.add_argument('--model_config', type=str, required=True, help='config.json of a run trained on this dataset, for its output names')
    parser.add_argument('--log_dir', type=str, required=True)
    parser.add_argument('--perc_downsample', type=float, default=1.0)
    parser.add_argument('--run_downstream', action='store_true', help='electron density and dipole moment')
    args = parser.parse_args()

    os.makedirs(args.log_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(message)s',
        handlers=[logging.StreamHandler(), logging.FileHandler(os.path.join(args.log_dir, 'promolecular_baseline.log'))],
    )
    psi4.core.be_quiet()

    # a bare inference object, used only for its metric and downstream methods, no model is loaded
    inference = QMugsInference.__new__(QMugsInference)
    with open(args.model_config, 'r') as f:
        inference.config = json.load(f)
    inference._qmugs_archive_maps = {}

    # same subset rule as qmugs_densmat_inference.py
    meta = SimplePickleDataset(basedir=args.basedir, label='testset', preload=False)
    ntotal = meta.ntotal
    subset = list(range(ntotal))
    if args.perc_downsample < 1.0:
        size = max(1, int(ntotal * args.perc_downsample))
        subset = sorted(int(i) for i in np.random.default_rng(0).choice(ntotal, size=size, replace=False))
    dataset = SimplePickleDataset(basedir=args.basedir, label='testset', subset=subset, preload=False)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    logging.info(f'{len(subset)} of {ntotal} test conformers, downstream {args.run_downstream}')

    state = inference._init_streaming_metric_state(CRITERIONS)
    per_matrix_metrics = []
    conformers = []
    for batch in loader:
        dim = int(batch.density_matrix_dim[0].item())
        n_pad = int(round((np.sqrt(8 * batch.y.numel() + 1) - 1) / 2))
        delta = inference._fold_padded_upper_triangle(batch.y.reshape(-1), dim, n_pad) # (dim, dim)
        promolecular = inference._fold_padded_upper_triangle(batch.promolecular_upper_triangle.reshape(-1), dim, n_pad) # (dim, dim)
        true_mat = delta + promolecular
        pred_mat = promolecular.clone()
        conformers.append([str(batch.chembl_id[0]), str(batch.conformer_id[0])])

        downstream_metric_values = None
        downstream_record_values = None
        if args.run_downstream:
            downstream_metric_values, downstream_record_values = inference.run_downstream_calculations(
                downstream_calculations=['electron_density', 'dipole_moment'],
                pred_mat=pred_mat,
                true_mat=true_mat,
                batch=batch,
                batch_index=0,
                qmugs_data_dir=args.qmugs_data_dir,
                artifacts_dir=os.path.join(args.log_dir, 'artifacts'),
                **DOWNSTREAM_SETTINGS,
            )
        inference._update_streaming_metric_state(
            state=state,
            pred_mat=pred_mat,
            true_mat=true_mat,
            batch=batch,
            batch_index=0,
            criterions=CRITERIONS,
            save_per_matrix_metrics=True,
            per_matrix_metrics=per_matrix_metrics,
            downstream_metric_values=downstream_metric_values,
            downstream_record_values=downstream_record_values,
        )

    results = inference._finalize_streaming_metric_state(state)
    with open(os.path.join(args.log_dir, 'global_evaluation_metrics.json'), 'w') as f:
        json.dump(results, f, indent=1, default=float)
    with open(os.path.join(args.log_dir, 'per_matrix_metrics.json'), 'w') as f:
        json.dump(per_matrix_metrics, f, default=float)
    with open(os.path.join(args.log_dir, 'conformers.json'), 'w') as f:
        json.dump(conformers, f)
    for name in ['mae', 'relative_frobenius_error', 'r2_per_matrix', 'electron_count_error', 's_metric_relative_error',
                 'idempotency_relative_defect', 'electron_density_integrated_l2_error', 'dipole_euclideian_error_au']:
        if name in results:
            logging.info(f'{name}: {results[name]}')
    logging.info(f'wrote {args.log_dir}')
