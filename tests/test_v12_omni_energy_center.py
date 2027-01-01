import torch

from experiments.multimodal import omni_v12_energy_center as p


def test_command_is_the_original_with_consistent_forecast_mean():
    for dtype in (torch.float32, torch.float64):
        for axes in (1, 2, 5, 7, 8):
            command = torch.rand(12, 4, axes, dtype=dtype) * 2 - 1
            paths = torch.rand(12, 8, 4, axes, dtype=dtype) * 2 - 1
            command[0] = 1
            command[1] = -1
            command[2] = 0
            paths[2] = 0
            before = command.clone()
            initial = paths.clone()
            cmd, out = p.forecast(command, paths)
            assert cmd is command and torch.equal(before, command) and torch.equal(paths, initial)
            assert out.abs().max() <= 1 and not out[2].any()
            assert (out[0] == 1).all() and (out[1] == -1).all()
            torch.testing.assert_close(
                out.mean(1), command, atol=3.0e-7 if dtype == torch.float32 else 2.0e-14, rtol=0.0
            )


def test_nearest_feasible_sequence_satisfies_projection_condition():
    command = torch.rand(24, 4, 6, dtype=torch.float64) * 1.98 - 0.99
    raw = torch.rand(24, 8, 4, 6, dtype=torch.float64) * 2 - 1
    out = p.project(raw, command)
    other = p.project(raw.flip(1), command)
    assert ((raw - out) * (other - out)).sum(1).max() < 1.0e-10
    torch.testing.assert_close(out.flip(1), other)
    torch.testing.assert_close(out, p.project(out, command))
