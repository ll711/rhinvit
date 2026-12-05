#!/bin/sh
set -u
cd /workspace
logs=CVT/benchmarks/stages
mkdir -p "$logs"

while [ ! -f CVT/experiments/train.exit ]; do sleep 5; done
if [ "$(cat CVT/experiments/train.exit)" != 0 ] || [ ! -f CVT/experiments/TRAINING_DONE.json ]; then
    printf 'Training did not complete successfully.\n'
    exit 125
fi

stage() {
    name=$1
    shift
    if [ -f "$logs/$name.exit" ] && [ "$(cat "$logs/$name.exit")" = 0 ]; then return 0; fi
    if [ -f CVT/benchmarks/PAUSE_REQUEST.json ]; then
        printf '%s paused before %s\n' "$(date -u '+%FT%TZ')" "$name"
        exit 75
    fi
    printf '%s starting %s\n' "$(date -u '+%FT%TZ')" "$name"
    python "CVT/scripts/$@" >> "$logs/$name.log" 2>&1
    code=$?
    printf '%s\n' "$code" > "$logs/$name.exit"
    printf '%s finished %s with exit %s\n' "$(date -u '+%FT%TZ')" "$name" "$code"
    if [ "$code" = 75 ]; then exit 75; fi
}

stage video_sustained video.py --phase sustained
stage video_sequences video.py --phase clips
stage accuracy accuracy.py --models D E A B C SingleConv V3 CvT V1
stage image_main benchmark.py --axis main --models D E A B C SingleConv V3 CvT V1 CvT-depth-input CvT-depth-attn
stage module_latency video.py --phase modules
stage image_batch benchmark.py --axis batch --models D E A B C SingleConv V3 CvT V1
stage accuracy_resolutions accuracy.py --panel --models D E A B C SingleConv V3 CvT
stage reports report.py
