###########################################################################################
# Training of the DeepDFT density model (hydragnn/decoders/deepdft/) on an existing pickle dataset
# in the QMugs layout, MD17 ethanol or QMugs. Not a 1-RDM model: the network predicts the electron
# density at probe points, and the target is the density of the stored density matrix there.
#
# Settings of the reference (references/deepdft/deepdft_code/runner.py, npj Methods):
#   Adam at learning rate 1e-4 times 0.96 to the power (step / 100,000), MSE of the probe densities,
#   2 molecules per step with 1000 fresh probes each, fixed validation probes, 5000 per molecule
# The decay is applied once per epoch by DeepDFTLearningRateDecay, since train_validate_test calls
# scheduler.step once per epoch; see README.md, "Deviations from the reference".
#
# Run with the HydraGNN environment through scripts/dcc/deepdft_density_train_dcc.sh.
###########################################################################################

import os, sys, json
import logging
import argparse
import random

import numpy as np
import torch

# ----------------------------------------------------------------------------------------------------
# FIX random seed, as in qmugs_densmat_train.py
random_state = 0
torch.manual_seed(random_state)
random.seed(random_state)
np.random.seed(random_state)
# ----------------------------------------------------------------------------------------------------

import hydragnn
from hydragnn.decoders import DeepDFTDensityModel
from hydragnn.utils.model import print_model
from hydragnn.utils.print.print_utils import log
from hydragnn.utils.datasets.pickledataset import SimplePickleDataset

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'qmugs'))
from utils.utils import density_matrix_variables, DensityMatrixDataset

DATASETS = {
    'md17': '/work/xw262/md17/MD17ethanol_pbe_def2svp_delta_uptr_overlap.pickle',
    'qmugs': '/work/xw262/qmugs/QMugs001_max800_delta_uptr_decodercmp_overlap.pickle',
}


class DeepDFTLearningRateDecay:
    '''learning rate of the reference, the initial rate times 0.96 to the power (steps done / 100,000), set once per epoch'''

    def __init__(self, optimizer, initial_lr: float, steps_per_epoch: int, epoch_start: int):
        self.optimizer = optimizer
        self.initial_lr = initial_lr
        self.steps_per_epoch = steps_per_epoch
        self.epochs_done = epoch_start
        self.apply()

    def apply(self):
        '''set the rate of every parameter group from the number of steps done'''
        for group in self.optimizer.param_groups:
            group['lr'] = self.initial_lr * 0.96 ** (self.epochs_done * self.steps_per_epoch / 100000.0)

    def step(self, val_loss=None):
        '''called by train_validate_test after each epoch; the validation loss is not used'''
        self.epochs_done += 1
        self.apply()
        # one line per epoch in run.log, read by deepdft_density_figs.py for the training curves
        log(f'[INFO] DeepDFT learning rate after epoch {self.epochs_done - 1}: '
            f'{self.optimizer.param_groups[0]["lr"]:.10e} ({self.epochs_done * self.steps_per_epoch} steps done)', rank=0)

    def state_dict(self):
        return {'epochs_done': self.epochs_done}

    def load_state_dict(self, state):
        self.epochs_done = state['epochs_done']
        self.apply()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputfile', type=str, required=True, help='config json')
    parser.add_argument('--dataset', type=str, required=True, choices=sorted(DATASETS))
    parser.add_argument('--log', type=str, required=True, help='run name under logs/')
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--num_epoch', type=int, default=None)
    parser.add_argument('--everyone', action='store_true', help='kept for the shared SLURM conventions')
    args = parser.parse_args()

    with open(args.inputfile, 'r') as f:
        config = json.load(f)
    verbosity = config['Verbosity']['level']
    if args.batch_size is not None:
        config['NeuralNetwork']['Training']['batch_size'] = args.batch_size
    if args.num_epoch is not None:
        config['NeuralNetwork']['Training']['num_epoch'] = args.num_epoch
    decoder_config = config['NeuralNetwork'].get('DeepDFTDecoder')
    if decoder_config is None:
        raise ValueError('the config needs a NeuralNetwork.DeepDFTDecoder block')

    comm_size, rank = hydragnn.utils.distributed.setup_ddp()
    logging.basicConfig(level=logging.INFO, format=f'%(levelname)s (rank {rank}): %(message)s', datefmt='%H:%M:%S')
    hydragnn.utils.print.setup_log(args.log)
    writer = hydragnn.utils.model.get_summary_writer(args.log)
    log(f'[INFO] DeepDFT density training, dataset {args.dataset}: {DATASETS[args.dataset]}', rank=0)

    basedir = DATASETS[args.dataset]
    trainset = SimplePickleDataset(basedir=basedir, label='trainset')
    valset = SimplePickleDataset(basedir=basedir, label='valset')
    testset = SimplePickleDataset(basedir=basedir, label='testset')
    log(f'[DONE] trainset, valset, testset size: {len(trainset)} {len(valset)} {len(testset)}', rank=0)

    # the padded target length comes from the stored data, an upper triangle of the padded matrix
    var_config = config['NeuralNetwork']['Variables_of_interest']
    if var_config['output_names'] != ['density_matrix_delta_uptr']:
        raise ValueError("both pickles store 'density_matrix_delta_uptr'; set it as the only output name")
    padding_dim = int(trainset[0].y.numel())
    n_padded = (int(np.sqrt(8 * padding_dim + 1)) - 1) // 2
    assert n_padded * (n_padded + 1) // 2 == padding_dim, f'stored target length {padding_dim} is not a triangle number'
    if decoder_config['stored_target'] != 'delta':
        raise ValueError("the stored target of both pickles is the delta matrix; set DeepDFTDecoder.stored_target to 'delta'")
    log(f'[INFO] stored target: padded upper triangle of length {padding_dim}, padded dimension {n_padded}', rank=0)
    config['Variables'] = density_matrix_variables(output_names=var_config['output_names'], padding_dim=padding_dim)

    trainset = DensityMatrixDataset(trainset, config['Variables'])
    valset = DensityMatrixDataset(valset, config['Variables'])
    testset = DensityMatrixDataset(testset, config['Variables'])
    train_loader, val_loader, test_loader = hydragnn.preprocess.create_dataloaders(
        trainset, valset, testset, config['NeuralNetwork']['Training']['batch_size']
    )
    config = hydragnn.utils.input_config_parsing.update_config(config, train_loader, val_loader, test_loader)

    # the Base output head is never called; it keeps the stub width of the config, as for the Schur decoder
    stub_dim = config['NeuralNetwork']['Variables_of_interest']['output_dim']
    config['NeuralNetwork']['Architecture']['output_dim'] = list(stub_dim)
    config['NeuralNetwork']['Training']['precision'] = config['NeuralNetwork']['Training'].get('precision', 'fp32')
    hydragnn.utils.input_config_parsing.save_config(config, args.log)

    model = hydragnn.models.create_model_config(config=config['NeuralNetwork'], verbosity=verbosity)
    backbone_dtype = next(model.parameters()).dtype
    backbone_device = next(model.parameters()).device
    decoder_kwargs = {k: v for k, v in decoder_config.items() if k != 'enable'}
    model = DeepDFTDensityModel(model, **decoder_kwargs).to(device=backbone_device, dtype=backbone_dtype)
    model, _ = hydragnn.utils.distributed.distributed_model_wrapper(model, None, verbosity)

    # steps per epoch as train_validate_test counts them, so the decay follows the gradient steps actually taken
    steps_per_epoch = len(train_loader)
    if os.getenv('HYDRAGNN_MAX_NUM_BATCH') is not None:
        steps_per_epoch = min(steps_per_epoch, int(os.environ['HYDRAGNN_MAX_NUM_BATCH']))
    learning_rate = config['NeuralNetwork']['Training']['Optimizer']['learning_rate']
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    hydragnn.utils.model.load_existing_model_config(model, config['NeuralNetwork']['Training'], optimizer=optimizer)
    epoch_start = config['NeuralNetwork']['Training'].get('epoch_start', 0)
    scheduler = DeepDFTLearningRateDecay(optimizer, learning_rate, steps_per_epoch, epoch_start)
    log(f'[INFO] Adam, initial learning rate {learning_rate}, {steps_per_epoch} steps per epoch, decay 0.96 per 100000 '
        f'steps applied once per epoch, starting at epoch {epoch_start} with learning rate {optimizer.param_groups[0]["lr"]:.6e}', rank=0)
    print_model(model)

    hydragnn.train.train_validate_test(
        model,
        optimizer,
        train_loader,
        val_loader,
        test_loader,
        writer,
        scheduler,
        config,
        args.log,
        verbosity,
        plot_init_solution=False,
        plot_hist_solution=False,
        skip_prediction_plots=True,
        create_plots=True,
        compute_grad_energy=False,
        precision=config['NeuralNetwork']['Training']['precision'],
    )
    log('[DONE] DeepDFT density training', rank=0)
    hydragnn.utils.model.save_model(model, optimizer, args.log)
    if writer is not None:
        writer.close()
    torch.distributed.destroy_process_group()
    sys.exit(0)
