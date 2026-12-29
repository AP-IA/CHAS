#!/usr/bin/env bash
set -eu

DATA="${DATA_ROOT:-./data}"
TRAINER=CHAS

DATASET="${1:?Provide a dataset name}"
SEED=1
for SHOTS in 1 2 4 8 16
do
    if [ "$DATASET" = "imagenet" ]; then
        CFG=vit_b16_imagenet
    else
        CFG=vit_b16_few_shot
    fi
    DIR=output/few_shot/${DATASET}/shots_${SHOTS}/${TRAINER}/${CFG}/seed${SEED}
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
            TASK FS
        fi
done
