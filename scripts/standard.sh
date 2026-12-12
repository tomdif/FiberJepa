#!/usr/bin/env bash
# The standard suite uses a full local copy of the four LeWM archives.
set -euo pipefail

usage() {
    echo 'Usage: bash scripts/standard.sh [--dry-run] {data|fit|fiber|references|native|anchor|audit|all}'
}
dry=false
if [[ "${1:-}" == "--dry-run" ]]; then dry=true; shift; fi
if [[ $# != 1 ]]; then usage >&2; exit 2; fi
if [[ "$1" == "--help" || "$1" == "-h" ]]; then usage; exit 0; fi
if ! $dry; then source scripts/env.sh; fi
run() {
    printf '+'; printf ' %q' "$@"; printf '\n'
    if ! $dry; then "$@"; fi
}
tasks=(tworoom reacher cube pusht)
seeds=(0 42 3072)

prepare_data() {
    for task in "${tasks[@]}"; do run bash scripts/get_full.sh "$task"; done
    run python scripts/optics.py tworoom reacher pusht
    run python scripts/optics.py pusht --full
    run python scripts/small_rgb.py cube
    run python -c 'from scripts.audit_splits import assignment; assignment()'
}

fit_models() {
    run python -c 'from fiber import occlusion, border_search; occlusion.fit(); border_search.fit()'
    run python -c 'from pathlib import Path; from fiber.room import train; [train(seed=s, out=Path(f"models/room_{s}.pt")) for s in (0,42,3072)]'
    run python scripts/run_reach.py --train --device cuda
    for seed in "${seeds[@]}"; do
        run python scripts/train_neural.py --task cube --seed "$seed"
        run python scripts/train_push.py --device cuda --hidden 192 --steps 12000 --bs 1024 --seed "$seed"
        run python scripts/train_path.py --seed "$seed" --steps 28000 --full
        run python scripts/train_contact.py --seed "$seed"
        run python scripts/train_contact.py --seed "$seed" --no-match --save "models/contact_control_$seed.pt"
    done
}

fiber_panels() {
    run python scripts/run_room.py --modes fiber --splits official
    run python scripts/run_reach.py --device cpu --landing --tag land --splits official
    for seed in "${seeds[@]}"; do
        run python scripts/run_neural.py cube "models/neural_cube_$seed.pt" --tag fiber --splits official --batch 5
    done
    run bash scripts/push_prospective.sh
}

references() {
    run python tools/checkout.py le-wm INTACT-JEPA
    run python scripts/intact_weights.py
    for task in "${tasks[@]}"; do
        batch=50
        device=cuda
        if [[ "$task" == cube ]]; then batch=4; fi
        if [[ "$task" == reacher ]]; then batch=5; fi
        if [[ "$task" == tworoom ]]; then device="${INTACT_ROOM_DEVICE:-cuda}"; fi
        run python scripts/run_intact.py "$task" --device "$device" --splits official --batch "$batch"
    done
    run python scripts/run_lewm.py "${tasks[@]}" --splits official --device cuda
}

native() {
    run python tools/checkout.py le-wm
    run python scripts/native.py "${tasks[@]}" --agent lewm
    run python scripts/native.py tworoom reacher cube --agent fiber --seeds "${seeds[@]}"
    run python scripts/native.py pusht --agent covered --seeds "${seeds[@]}"
}

anchor() {
    for panel in official reserve; do
        run python scripts/anchor_test.py --split "$panel" --device "${ANCHOR_DEVICE:-cuda}"
    done
    run python scripts/check_anchor.py --out reports/anchor.json
}

audit() {
    run python -m tools.export_standard --out reports/standard
    run python scripts/check_prospective.py --out reports/prospective.json
}

case "$1" in
    data) prepare_data ;;
    fit) fit_models ;;
    fiber) fiber_panels ;;
    references) references ;;
    native) native ;;
    anchor) anchor ;;
    audit) audit ;;
    all) prepare_data; fit_models; fiber_panels; references; native; anchor; audit ;;
    *) usage >&2; exit 2 ;;
esac
