"""identity.contrastive on synthetic crops (CPU, no video, no checkpoints)."""
import numpy as np
import pytest
import torch

from tailcyclenet.identity.contrastive import train_contrastive
from tests.identity.test_pixid import _two_animal_crops


@pytest.mark.slow
def test_train_contrastive_recovers_identity_across_tracklets_and_leaves_rng_alone():
    """The default `--identity` recipe tells two textures apart through every row swap."""
    c, animal = _two_animal_crops()
    state = torch.get_rng_state()
    r = train_contrastive(c, device='cpu', npairs=32, max_batches=100, log=lambda *a: None)
    assert torch.equal(state, torch.get_rng_state())
    assert r['probs'].shape == (1, 2, 240, 2) and r['probs'].dtype == np.float16 and r['N'] == 2
    lab = r['probs'][0].astype(np.float32).argmax(-1)
    m = r['tid'] >= 0
    agree = (lab[m] == animal[m]).mean()
    assert max(agree, 1 - agree) > 0.95 and r['uniq'] > 0.9


def test_train_contrastive_without_enough_tracklets_fails_by_name():
    c, _ = _two_animal_crops(T=40)
    c['ok'][:, 3:] = False                                            # no tracklet of 4 frames
    assert train_contrastive(c, device='cpu', N=2, log=lambda *a: None) == {'fail': True}
