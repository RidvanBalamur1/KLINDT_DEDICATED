import pickle
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


def load_data(path: str) -> dict:
    """Load training data from a pickle file.

    Expected keys: images_train, responses_train, images_val, responses_val,
    images_test, responses_test, all_cells (optional),
    responses_test_by_trial (optional).
    """
    with open(path, 'rb') as f:
        return pickle.load(f)


class _RetinaDataset(Dataset):
    def __init__(self, images: np.ndarray, responses: np.ndarray,
                 img_mean: float, img_std: float):
        images = (images - img_mean) / img_std
        self.images = torch.from_numpy(images).float()
        self.responses = torch.from_numpy(responses).float()

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return self.images[idx], self.responses[idx]


def create_dataloaders(raw_data: dict, batch_size: int = 32,
                        cell_ids: list = None) -> dict:
    """Create train / validation / test DataLoaders.

    Args:
        raw_data:   dict from load_data().
        batch_size: mini-batch size.
        cell_ids:   optional list of cell IDs to select. raw_data must contain
                    an 'all_cells' key when this is used.

    Returns:
        {'train': DataLoader, 'validation': DataLoader, 'test': DataLoader}
    """
    neuron_indices = None
    if cell_ids is not None:
        all_cells = raw_data['all_cells']
        neuron_indices = np.array([all_cells.index(c) for c in cell_ids])

    def _select(resp: np.ndarray) -> np.ndarray:
        return resp[:, neuron_indices] if neuron_indices is not None else resp

    # Normalise images with training-set statistics
    img_mean = raw_data['images_train'].mean()
    img_std = raw_data['images_train'].std()

    splits = {}
    for name, img_key, resp_key in [
        ('train',      'images_train', 'responses_train'),
        ('validation', 'images_val',   'responses_val'),
        ('test',       'images_test',  'responses_test'),
    ]:
        ds = _RetinaDataset(raw_data[img_key], _select(raw_data[resp_key]),
                            img_mean, img_std)
        splits[name] = DataLoader(ds, batch_size=batch_size,
                                  shuffle=(name == 'train'), num_workers=0)

    return splits
