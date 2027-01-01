"""Architecture, action coordinates, supervision and data design."""

from __future__ import annotations

import math

from .layout import (
    COOL,
    INK,
    LIGHT,
    MUTED,
    ORANGE,
    SPAN,
    TEAL,
    TINT,
    TREE,
    WHITE,
    L,
)


def flow(b, y):
    """One shared representation, independent requests, and a separate target encoder."""
    a, c, d = L, L + 177, L + 375
    b.rect(L, y, SPAN, 195, COOL)
    b.tag(a + 14, y + 21, "Available observations")
    b.tag(c + 14, y + 21, "Shared prediction")
    b.tag(d, y + 21, "Requested output")
    b.rect(c + 13, y + 41, 136, 106, INK, radius=5)
    for j, (label, note) in enumerate(
        [
            ("Cameras", "Primary and wrist"),
            ("Sound and text", "Spectra and UTF-8"),
            ("Measurements", "State, force, action"),
        ]
    ):
        v = y + 48 + 44 * j
        b.text(a + 14, v, label, 10, "SansB")
        b.text(a + 14, v + 13, note, 8.5, "Sans", MUTED)
        b.arrow(a + 125, v + 2, c + 8, y + 95, TEAL, 1.15, 4)
    b.text(c + 81, y + 61, "12 memory slots", 10.6, "SansB", WHITE, "center")
    for j in range(12):
        b.rect(
            c + 28 + (j % 6) * 18,
            y + 74 + (j // 6) * 14,
            13,
            9,
            ["#A4E6DC", "#4FA8A5", "#78C7BC"][j % 3],
            radius=1,
        )
    b.line(c + 27, y + 106, c + 135, y + 106, "#638796")
    b.text(c + 81, y + 124, "One decoder", 9.8, "SansB", WHITE, "center")
    b.text(c + 81, y + 137, "Sensor + delay", 8.5, "Sans", "#C7DBE7", "center")
    for j, (k, label, note) in enumerate(
        [
            ("01", "Embedding", "Rank candidates"),
            ("02", "Measurement", "Estimate change"),
        ]
    ):
        v = y + 69 + 54 * j
        b.arrow(c + 153, y + 95, d - 7, v, TEAL, 1.15, 4)
        b.text(d, v - 10, k, 7.9, "CodeB", TEAL)
        b.text(d, v + 3, label, 9.95, "SansB")
        b.text(d, v + 16, note, 8.25, "Sans", MUTED)
    b.arrow(c + 80, y + 164, c + 80, y + 151, ORANGE, 1.3)
    b.text(c + 81, y + 181, "Optional goal or action prefix", 9.25, "SansB", ORANGE, "center")


def architecture(b):
    top = b.start(
        "architecture",
        "01    /    Architecture",
        "A common prediction interface",
        "What would a sensor measure now or later? The query specifies a sensor and a delay. The same weights answer every query.",
    )
    flow(b, top + 15)
    y = b.small(
        top + 217,
        "Figure 1. The thirteen-source model. At training time the encoder reads the target in a separate call. Its representation contributes to the loss and stays out of the observation memory.",
    )
    y = b.heading(y + 16, "Represent observations on their own clocks")
    y = b.para(
        y,
        "A history is a set of sensor values, availability masks and times at or before the current sample. A shared image encoder reads 64 × 64 RGB views. A second encoder accepts 64 × 64 log-mel patches with an optional stereo plane. Text arrives as up to 96 UTF-8 bytes per token block. A numeric adapter reads up to 16 channels with individual masks. Each token carries its sensor type and sample time.",
    )
    y = b.para(
        y + 8,
        "Calibration uses training data. A missing reading and a measured zero have different masks. The caller supplies the field order, units and sampling interval. A delay of eight refers to eight samples on that stream. It can correspond to different durations across datasets.",
    )
    y = b.heading(y + 14, "Read once and ask several questions")
    y = b.para(
        y,
        "Learned slots attend to visible tokens, then interact through self-attention. The main model has 12 slots of width 192, six attention heads and four mixing layers. Temporal and path summaries augment these slots. A two-layer cross-attention decoder reads them for each request. Queries never attend to each other. An earlier request cannot use a later request to access a longer command sequence.",
    )
    y = b.para(
        y + 8,
        "The latent prediction is a normalized 128-dimensional vector. The numeric output can add a change to the last observed value, with no such shortcut for a hidden channel. Image goals use the same encoder. The inverse query may also attend to differences between current and goal slots. Neither an environment index nor a task number enters the model.",
        limit=758,
    )
    b.finish(
        [
            ("Network", TREE + "fiber/multimodal/model.py"),
            ("Sensor inputs", "data.md#observation-rules"),
            ("Batched inference", "batching.md"),
            ("Predictor API", "predictor.md"),
        ]
    )


def draw_paths(b, y):
    """Exactly equal command sum. Each polyline has eight segments."""
    b.rect(L, y, SPAN, 156, COOL)
    left = L + 31
    right = L + 279
    mid = y + 83
    points = []
    for a, col, style in [(-43, TEAL, ()), (0, MUTED, (3, 3)), (43, ORANGE, ())]:
        pts = [
            (left + (right - left) * i / 8, mid + a * math.sin(math.pi * i / 8)) for i in range(9)
        ]
        b.trace(pts, col, 1.7, style)
        for i, j in pts[1:-1]:
            b.dot(i, j, 2.15, WHITE, col, 0.9)
        points.append(pts)
    b.dot(left, mid, 4.1, INK)
    b.dot(right, mid, 4.1, INK)
    b.text(left, mid - 10, "Start", 8, "SansB", INK, "center")
    b.text(right, mid - 10, "End", 8, "SansB", INK, "center")
    b.tag(L + 15, y + 19, "Integrated commands")
    b.line(L + 307, y + 14, L + 307, y + 142, LIGHT)
    b.tag(L + 325, y + 19, "Vertical increments")
    zero = y + 84
    b.line(L + 324, zero, L + 487, zero, MUTED, 0.8)
    for j, p in enumerate((points[0], points[2])):
        for i in range(8):
            delta = p[i + 1][1] - p[i][1]
            b.rect(
                L + 327 + i * 20 + j * 7.8,
                zero + min(0, delta * 2.4),
                6.75,
                abs(delta) * 2.4,
                (TEAL, ORANGE)[j],
            )
            if j == 0:
                b.text(L + 334 + i * 20, y + 143, str(i + 1), 8.25, "Code", MUTED, "center")
    b.text(L + 405, y + 35, "Sum = 0 for each path", 8.3, "Sans", MUTED, "center")


def coordinates(b):
    top = b.start(
        "coordinates",
        "02    /    Method",
        "A family of action sequences",
        "A hand can move to the same destination along paths with different effects on nearby objects. Which part of the command makes the difference?",
    )
    draw_paths(b, top + 15)
    y = b.small(
        top + 180,
        "Figure 2. An exact construction in command space. Eight increments sum to the same vector along each trace. The two arcs reverse the order of their vertical increments. Contact can change the realized endpoint.",
    )
    y = b.heading(y + 16, "Hold the integral fixed")
    y = b.para(
        y,
        "For h commands with D actuator channels, the mean fixes one linear constraint per channel. The remaining D(h - 1) directions form the zero-sum subspace. A particular mean plus this subspace gives a fiber. In the earlier visual controller the map was a fitted free-motion response. Here the map is simply the mean of a command prefix.",
    )
    y = b.para(
        y + 9,
        "Let u(t) denote the command at t = 0, …, h - 1. The model stores the mean and at most seven nonconstant cosine coefficients for each actuator. The factor below makes total squared coefficient magnitude equal to mean squared command magnitude when the basis is complete.",
    )
    b.rect(L, y + 11, SPAN, 50, TINT)
    b.text(L + 14, y + 31, "c(0) = mean of u(t)", 10.5, "CodeB", TEAL)
    b.text(L + 14, y + 49, "c(k) = (√2 / h) Σ u(t) cos[π k (t + 1/2) / h]", 10.55, "Code", INK)
    y = b.small(
        y + 70,
        "The sum is over the h commands. Retain k from 1 to min(7, h - 1). Zero-pad unused coefficients. The transform is invertible at h = 1, 4 and 8. Beyond eight commands, high-frequency detail may be lost.",
    )
    y = b.heading(y + 15, "Order can survive even when the mean is zero")
    y = b.para(
        y,
        "For each pair of actuators, sum the oriented areas swept out by the partial sums and their next increments. This is half the sum over i &lt; j of [u(i)u(j)ᵀ - u(j)u(i)ᵀ]. At the full horizon, reversing the sequence negates the area. Parallel commands yield zero area, so the coefficients still matter.",
    )
    y = b.para(
        y + 9,
        "A fair coordinate comparison preserves the same information. We compare mean alone, raw chronology, cosine coefficients and the same choices with area features. A win against the mean alone cannot establish an advantage over a time-ordered input.",
        limit=759,
    )
    b.finish(
        [
            ("Prefix transform", TREE + "fiber/multimodal/actions.py"),
            ("Order controls", "order.md"),
            ("Visual fibers", TREE + "docs/method.md"),
            ("Geometry", TREE + "docs/differences.md"),
        ]
    )


def training(b):
    top = b.start(
        "training",
        "03    /    Training",
        "How the model learns",
        "The model predicts the representation of a withheld input and, where measured, a physical quantity. Both sides of the match receive gradients.",
    )
    y = b.heading(top + 15, "Match an observation to an independently encoded target")
    y = b.para(
        y,
        "Let p and z denote the unit vectors for a prediction and its target. The matching score is their dot product divided by 0.07. For distinct aligned examples, average cross-entropy in the two retrieval directions. Add 0.25 times one minus the paired cosine and 0.1 times a spread penalty on each side. The penalty averages the positive shortfall of √d times the per-axis standard deviation below 0.65, with a variance floor added for numerical stability.",
    )
    y = b.para(
        y + 8,
        "Repeated text targets use a shared gallery of unique labels. Separate losses supervise physical changes, action prediction and paired scene interventions. The full recipe uses human descriptions and observed physical measurements. It is partly supervised.",
    )
    y = b.heading(y + 15, "Add sources while rehearsing previous observations")
    y = b.table(
        y + 3,
        [163, 74, 78, 193],
        ["Checkpoint", "Steps", "Weights", "Added supervision"],
        [
            ("unified_s0", "26,624", "4.44 M", "Eleven initial sources"),
            ("shared12_s0", "26,624", "4.44 M", "Human descriptions and photos"),
            ("integrated_s0", "15,600", "4.77 M", "Robot descriptions and goals"),
            ("correction13_s0_latent", "12,288", "4.88 M", "Numeric readout"),
            ("fiber13_s0", "6,144", "5.00 M", "Adaptive numeric correction"),
        ],
        left=(0, 3),
        highlight=(4,),
        row_height=22,
    )
    y = b.small(
        y + 7,
        "Table 1. Steps are incremental. The final two stages freeze the backbone. Counts include the readout used at inference. Earlier models and controls are separately named throughout this report.",
    )
    y = b.para(
        y + 13,
        "The initial stage shuffles 1,024 cycles of 26 batches of 128 examples. The second stage combines 256 human caption triples with 128 earlier examples per step. Each new caption independently predicts the other sensors. The model also predicts a withheld sensor from two others. We revisit older examples throughout the joint stage.",
    )
    y = b.para(
        y + 8,
        "Joint training alternates 256 caption triples and 128 goal examples. It adds 64 Bridge demonstrations per update and retains the original batch of 128. A frozen-backbone readout then learns from 32,768 training windows per original numeric source. A final adaptive stage uses 16,384 examples per source, including synthetic dynamics and passive robot histories.",
    )
    y = b.para(
        y + 8,
        "The numeric corrections require eligible histories and no supplied goal cue. We also evaluate the uncorrected model to expose the effect of this difference. The final checkpoint has 4,998,714 parameters. All reported stages use their last update.",
        limit=756,
    )
    b.finish(
        [
            ("Initial fit", "protocol.md"),
            ("Continuation", "continuation.md"),
            ("Joint training", "integration.md"),
            ("Readout", "refinement.md"),
            ("Adaptive mixing", "dynamics.md"),
        ]
    )


def datasets(b):
    top = b.start(
        "datasets",
        "04    /    Data",
        "Thirteen sources of experience",
        "The same prediction model sees simulated interventions, people speaking and moving, and robots interacting with the physical world.",
    )
    y = b.table(
        top + 16,
        [132, 92, 89, 195],
        ["Source", "Train", "Evaluation", "Measurement or sampling unit"],
        [
            ("PushT", "42,519", "7,555", "Pusher and object motion"),
            ("TwoRoom", "31,202", "5,450", "Navigation and path choice"),
            ("Reacher", "65,131", "12,224", "Planar arm motion"),
            ("Cube", "73,344", "12,224", "Manipulation with contact"),
            ("LIBERO", "155,036", "24,399", "Simulated arm and descriptions"),
            ("DROID", "105,412", "13,528", "Recorded manipulation"),
            ("Sliding pad", "98,304", "8,192", "Matched cart interventions"),
            ("Speech Commands", "84,843", "11,005", "Individual spoken words"),
            ("SoundAct", "24,869", "3,150", "Stereo sound and wrist video"),
            ("CRIA", "962,551", "163,216", "Arm, force and control setpoints"),
            ("WISDM", "2,064,486", "566,118", "Phone movement windows"),
            ("SpokenCOCO", "587,064", "25,035", "Photo descriptions read aloud"),
            ("BridgeData V2", "40,702", "1,769", "Labeled robot demonstrations"),
        ],
        left=(0, 3),
        size=9.1,
        row_height=21.2,
        highlight=(11, 12),
    )
    y = b.small(
        y + 8,
        "Table 2. Counts in the processed collections. Robot and phone windows can overlap. Speech counts are recordings. Bridge counts are demonstrations. The evaluation column lists the main partition before any origin sampling. Additional tasks, watch data and higher friction are separate holdouts.",
    )
    y = b.heading(y + 15, "Independence and sampling")
    y = b.para(
        y,
        "The physical studies sample up to four origins per eligible robot episode or specify an all-origin analysis with equal weight per recording. The sliding task uses 4,096 pairs. The wearable analysis gives each of nine people one vote. TwoRoom adds matched interventions to the training set. The number of windows is a poor measure of independent evidence.",
    )
    y = b.para(
        y + 8,
        "For paired intervals we resample the experimental unit jointly across alternatives, usually with 20,000 bootstrap draws. Each photograph retains its caption set. A Bridge session retains its demonstrations and both voices. Repeated training seeds use the same evaluation examples. Intervals are descriptive, with no adjustment across unrelated comparisons.",
    )
    y = b.para(
        y + 8,
        "The experiments are internal. We fixed the main controls before scoring their reserved cases. Earlier results influenced later designs. The public records distinguish development, reuse of earlier tests, new holdouts and transfer to other collections.",
        limit=760,
    )
    b.finish(
        [
            ("Data preparation", "data.md"),
            ("Caption split", "spoken.md"),
            ("Robot split", "bridge.md"),
            ("Data credits", TREE + "THIRD_PARTY.md"),
            ("Score definitions", "protocol.md"),
        ]
    )
