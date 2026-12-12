"""Integration test. Compare native resets to constructing a new environment per start."""

from fiber.evaluate import evaluate
from fiber.intact import Intact
from fiber.reach import ReachPolicy

if __name__ == "__main__":
    for task, policy in [
        ("reacher", ReachPolicy("models/reach_0.pt")),
        ("cube", Intact("cube", 0, "cuda")),
    ]:

        def run(reuse):
            return evaluate(policy, task, "val", n=24, seed=43, batch=3, reuse=reuse)

        ref = run(False)
        new = run(True)
        print(task, ref["elapsed"], new["elapsed"], flush=True)
        # CubeEnv consumes additional randomness in native reset even
        # with a fixed seed. Require byte equality to enable pooling.
        equal = sum(a == b for a, b in zip(ref["outcomes"], new["outcomes"]))
        print(task, "matching action sequences", equal, flush=True)
        if task == "reacher":
            assert equal == len(ref["outcomes"])
        else:
            print("Cube always constructs fresh environments by default.")
