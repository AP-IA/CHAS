#!/usr/bin/env bash
set -eu

DATA="${DATA_ROOT:-./data}"
TRAINER=CHAS

DATASET="${1:?Provide a dataset name}"

if [ "$DATASET" = "imagenet" ]; then
CFG=vit_b16_imagenet
else
CFG=vit_b16
fi

SHOTS=16
SEED=1
DIR=output/base2new/train_base/${DATASET}/shots_${SHOTS}/${TRAINER}/${CFG}/seed${SEED}
if [ -d "$DIR" ]; then
    echo "Oops! The results exist at ${DIR} (so skip this job)"
else
    python train.py \
    --root "$DATA" \
    --seed ${SEED} \
    --trainer ${TRAINER} \
    --dataset-config-file configs/datasets/${DATASET}.yaml \
    --config-file configs/trainers/${TRAINER}/${CFG}.yaml \
    --output-dir ${DIR} \
    DATASET.NUM_SHOTS ${SHOTS} \
    DATASET.SUBSAMPLE_CLASSES base \
    TASK B2N
fi
