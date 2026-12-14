# Ask one model about different observations

`fiber-jepa predict` reads a local JSON file containing one request or an array of independent requests. Each row can ask about several missing observations and future times. It loads the checkpoint once and makes **one batched prediction**. Optional cues and candidate galleries are encoded separately with that same model. There is no server, hardware driver or automatic model selection.

[Example file](../../examples/forecast.json) · [Forecast code](../../fiberjepa/forecast.py) · [Python interface](predictor.md) · [Tests](../../tests/test_forecast.py)

## Run the example

From the repository root, install the package and fetch the [thirteen-source model](integration.md). The example needs only PyTorch, NumPy and the checkpoint. The `unified` extra includes the image reader.

```bash
python -m pip install -e '.[unified]'
python tools/artifacts.py fetch multimodal-thirteen
fiber-jepa predict examples/forecast.json --compact
```

The default for `predict` is `fiber13_s0` with 4,998,714 parameters. It checks the [published digest](../artifacts/multimodal-thirteen.json) before loading. The [caption comparison](predictor.md#rank-your-own-descriptions) retains its original twelve-source default. To reproduce a previous JSON query, pass the corresponding `--checkpoint` and `--sha256` from its [manifest](../artifacts/multimodal-twelve.json).

Two independent experiments share the batch.

- A simulated friction trial includes the three most recent state and contact readings, two earlier commands and the next eight commands. It asks about motion after four and eight steps and contact after eight. The inputs come from the first trace of [the generator](../../experiments/multimodal/shear.py) at seed 713. The two state estimates and contact estimate have three, three and two coordinates.
- A navigation query contains a starting point and eight planned commands from the first [two-room development layout](voice.md), plan index one. This example deliberately omits the camera. Each output is a two-coordinate position estimate. A number returned without a picture does not imply the model could see the doors.

The results contain the checkpoint digest, parameter count and a `rows` array. Each row preserves the order of its `requests`. Every result normally includes an `embedding`. A state or contact query can also return `values` and `units`. When choices are provided, `matches` holds zero-based candidate indices and cosine scores, with the highest score first. `--compact` omits embeddings only where it can show another result.

## Combine a photograph and recording

Put a photograph and a mono 16 kHz PCM16 WAV in the same folder as a file named `question.json`. Replace the sample answers with plausible descriptions. The recording must be complete before the query.

```json
{
  "history": {
    "rgb": {"files": ["scene.jpg"], "transform": "photo"},
    "audio": {"kind": "speech", "file": "description.wav"}
  },
  "requests": [["text", 0]],
  "choices": {
    "text": [
      "a dog runs across a field",
      "a child rides a bicycle",
      "people are standing near a bus"
    ]
  }
}
```

```bash
fiber-jepa predict question.json --top 2 --compact
```

Time zero asks for the missing sentence in this scene. The possible answers stay out of the observed history. The model cannot generate a transcript or tell whether the gallery includes the right answer. To compare the two inputs with each one alone, see [the caption command](predictor.md#rank-your-own-descriptions).

## File format

`history` and `requests` are required. The optional fields are `calibration`, `plan`, `cue` and `choices`. Supply only trusted local files. Relative image and WAV paths resolve from the JSON folder. The checkpoint path resolves from the working directory.

| Field | Representation | Convention |
| --- | --- | --- |
| `history.rgb` or `history.wrist` | `{"files":["a.png","b.png"],"times":[-4,0]}` | Oldest first. `frame` resizes to 64 × 64. `photo` resizes to 80 × 80 and center crops. Both use RGB order and ignore EXIF rotation. |
| `history.text` | A nonempty UTF-8 string | Lowercase and collapse whitespace. Preserve punctuation and all text blocks. |
| `history.audio` | `{"file":"clip.wav","kind":"word"}` | `word` for a 16 kHz mono word up to 1 s, `speech` for a full 16 kHz mono utterance, `stereo` for a 48 kHz two-channel 400 ms observation. All WAV files use signed PCM16. |
| `history.state`, `history.touch` or `history.action` | `{"values":[[0.2,null],[0.3,1]],"times":[-2,0]}` | Up to 16 coordinates per reading. `null` masks individual measurements. Omit wholly absent streams. Actions use the training convention. |
| `requests` | `[["text",0],["state",4]]` | Pairs of sensor name and nonnegative integer horizon, up to the model maximum. The published training tasks emphasize 0, 1, 4 and 8. |
| `calibration` | E.g. `"tworoom"`, `"shear"` or `"standardized"` | Required for state or touch inputs. A name applies the matching training mean and scale to physical values. It is never passed to the predictor. |
| `plan` | `[[0.1,0.2],[0.0,0.3]]` | One complete command per future step in training units. Cover every requested horizon. The example covers up to two steps. |
| `cue` | E.g. `{"text":"left"}` | A separate goal observation, encoded like a history. Available to positive horizons only. |
| `choices` | Sensor name to a list of alternative observations | Use the same format as the corresponding history entry. Only requested sensors can have a gallery. |

Times, when supplied, must increase strictly and end at or before zero. Without times, histories are consecutive and end at zero. Offset `h` sees only the first `h` commands. Omitting `plan` asks for a passive future. A zero-valued plan supplies actual zeros. One row's time unit is the sampling period of that experiment. A video frame, a word and an inertial measurement do not automatically share a real-world clock.

When using `standardized` units, only a numeric target already in the history has a known width. A native calibration gives a width even when that target was withheld. The CLI never interprets the numeric readout of an image, text, audio or action query as physical measurements. Only state and contact have that interpretation.

Use small candidate lists here. For large galleries use [blocked search](predictor.md#find-the-nearest-matching-observation). A custom checkpoint requires its own `--checkpoint` and `--sha256`. Choose `--device cuda` where available. The model is a research predictor. The ability to process a sensor combination does not establish training coverage, prediction accuracy or suitability for controlling hardware.
