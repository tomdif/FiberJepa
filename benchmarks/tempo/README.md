# Fiber-JEPA Tempo

Can a robot learn which pushes leave enough time for the next one? The [registered protocol](protocol.md) tests that question on 9,600 new simulated puzzles. The strict limit gives the fingertip 16 moves to get the part into place and nine more to stay there.

[Controller](../../fiber/tempo/controller.py) · [Training and evaluation](../../experiments/tempo/) · [Model and code hashes](lock.json) · [Geometry and cameras](settings.json) · [Starts and goals](cases.csv)

The strict experiment compares twenty arms with three model fits each. Separate continuations measure recovery when time is extended. Scores in the development directory are exploratory. The test below checks the portable RGB interface and the locked benchmark against earlier engineering cases only.

```bash
source scripts/pro_env.sh
python -m experiments.tempo.preflight
```

After installing the environment and fetching the registered weights, practice collections and inherited study assets, run the following commands from the repository root. Use an empty local results directory for a new run. The second command also works with the published numeric records once downloaded.

```bash
python -m experiments.tempo.run run
python -m experiments.tempo.run replay
```
