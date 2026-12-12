"""Compare the endpoints and shape of two plans under a fitted response."""

from fiberjepa.demo import experiment

if __name__ == "__main__":
    report = experiment()
    print(f"Target {report['goal']}")
    print(f"Midpoint separation {report['midpoint_separation']:.2f}")
    print(f"Maximum endpoint error {report['max_endpoint_error']:.2e}")
