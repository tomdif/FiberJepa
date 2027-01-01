"""Visual controls, episode resets, spatial tokenization and offline targets."""

import numpy as np
import pytest
import torch


def test_signed_candidates_share_the_row_and_only_replace_actions():
    from experiments.multimodal.omni_v12_action_effect import alternatives

    u = torch.arange(18 * 12).reshape(18, 12)
    s = alternatives(u, "signed")
    q = alternatives(u, "swap")
    assert s.shape == (18, 7, 12)
    assert torch.equal(s[:, 0], u) and torch.equal(s[:, -1], -u)
    assert torch.equal(q[:, :-1], s[:, :-1]) and torch.equal(q[:, -1], u.roll(13, 0))


def test_snapshot_hash_checks_initial_rgb():
    from experiments.multimodal.omni_v12_fixed_snapshot import hash_arrays

    im = np.zeros((64, 64, 3), dtype=np.uint8)
    h = hash_arrays(np.ones(5), im)
    im[1, 2, 0] = 1
    assert hash_arrays(np.ones(5), im) != h
    assert hash_arrays(im[::-1]) == hash_arrays(im[::-1].copy())


def test_closed_controller_observes_fourth_pulse_and_releases():
    from experiments.multimodal.omni_v12_fixed_transport import Transport

    class Mock(Transport):
        position = np.zeros(2)

        def encode(self, im):
            return torch.tensor(self.position.copy(), dtype=torch.float32), np.array(
                [3 * im[0, 0, 0], 0.0, -0.2]
            )

    actor = Mock(None, None, torch.eye(2), variant="drag")
    x = np.zeros((2, 2, 3), dtype=np.uint8)
    actor.reset(x, x + 1)
    motion = np.array([[0, 1.0], [-1.0, 0]])
    cmds = []
    for t in range(48):
        u = actor.decide(x)
        cmds.append(u)
        actor.position += u[:2] @ motion
    assert len(actor.basis) == 4
    np.testing.assert_allclose(actor.rot, motion, atol=1.0e-6)
    assert np.max(np.abs(cmds)) <= 1.0 and cmds[-1][-1] < 0 and actor.mode == "release"


def test_vq_dictionary_and_direct_goal_dependence():
    from experiments.multimodal.omni_v12_grid_compile import Direct, dictionary, tokenize

    x = np.full((2, 72, 72, 3), 24, np.uint8)
    x[:, :8, 16:24] = 50
    x[0, 16:24, 40:48] = 70
    x[1, 24:32, 40:48] = 70
    book = dictionary(x)
    np.testing.assert_array_equal(tokenize(x, book), [[2, 23], [2, 32]])
    table = np.zeros((81**2, 81), dtype=np.uint8)
    table[2 * 81 + 23, 32] = 1
    direct = Direct(book, np.array([[0, 0], [1, 0]]), table, "coupled")
    np.testing.assert_array_equal(direct(x[:1], x[1:]), [[1, 0]])
    with pytest.raises(ValueError):
        tokenize(np.zeros_like(x), book)


def test_reverse_search_rejects_invalid_and_leaves_unreachable_unlabeled():
    from experiments.multimodal.omni_v12_grid_compile import reverse_reach

    def stay(q, axis):
        return q

    table, optimal, d, stats = reverse_reach(stay, np.array([[0, 0], [1, 0]]))
    assert stats["states"] == 6480 and stats["depth"] == 0 and stats["reachable"] == 6480
    assert not optimal.any() and d[1, 1] == 0 and d[1, 0] == 100 and not table.any()


def test_rhythm_features_ignore_uniform_occlusion_and_predict_direction():
    from experiments.multimodal.omni_v12_ant_rhythm import Vision, get_encoder, select

    row, col = np.indices((64, 64))
    image = np.stack([row + 20, col + 25, np.zeros_like(row) + 100], 2).astype(np.uint8)
    eye = Vision(get_encoder(image[None]))
    shift = image.copy()
    shift[:, :, 0] += 7
    shift[10:35, 20:35] = 0
    np.testing.assert_allclose(eye(shift) - eye(image), [7, 0])
    pred = np.zeros((2, 6, 2))
    pred[1, :, 0] = 7
    assert select(np.array([7, 0]), pred, np.zeros((2, 6)), 24) == 1
