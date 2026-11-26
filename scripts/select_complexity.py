"""Scan K=2, 4, 8, 16, 32 per ME and select minimum held-out deviance."""

import argparse

import torch

from scripts.data.dials import load_dataset
from scripts.data.grouping import group_lumisections
from scripts.models.complexity import select_components, selection_source_fingerprint
from scripts.models.config import CAMPAIGNS, DEFAULT_CAMPAIGN, DIALS, OUT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default=DIALS)
    parser.add_argument('--campaign', choices=CAMPAIGNS, default=DEFAULT_CAMPAIGN)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dataset = load_dataset(args.data, split=True, years=[2024, 2025, 2026],
                           quality_split=True, campaign=args.campaign)
    dataset['selection_source_sha256'] = selection_source_fingerprint(dataset)
    dataset = group_lumisections(dataset, min_recorded_lumi=1.)
    select_components(dataset, OUT/'dataset'/args.campaign/'complexity',
                      OUT/'plots'/args.campaign/'complexity')


if __name__ == '__main__':
    main()
