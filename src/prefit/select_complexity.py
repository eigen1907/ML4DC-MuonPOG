"""Scan K=2, 4, 8, 16, 32 per ME and select minimum held-out deviance."""

import argparse

import torch

from src.dataset.build import load_dataset_for_mode
from src.prefit.complexity import select_components
from src.config import CAMPAIGNS, DEFAULT_CAMPAIGN, DIALS, PLOTS_MODEL_OUT, PREFIT_OUT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default=DIALS)
    parser.add_argument('--campaign', choices=CAMPAIGNS, default=DEFAULT_CAMPAIGN)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dataset = load_dataset_for_mode('ls_group_1pb', root=args.data,
                                    years=(2024, 2025, 2026), campaign=args.campaign)
    select_components(dataset, PREFIT_OUT/'complexity',
                      PLOTS_MODEL_OUT/'complexity')


if __name__ == '__main__':
    main()
