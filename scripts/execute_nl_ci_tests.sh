#!/bin/bash

# PCMCI and PCMCI+ with the nonlinear GPDC CI test on the nonlinear TCD-Arena datasets.
# Usage (from the cd_zoo root): ./scripts/execute_nl_ci_tests.sh <data_release_dir> <save_dir>

if [[ $# -ne 2 ]]; then
    echo "Usage: $0 <data_release_dir> <save_dir>"
    exit 1
fi

cmd="python benchmark.py -m method="
cmd2="ds_name="
cmd3="which_dataset='range(0,40)' data_base_path=$1/ save_path=$2"

data_paths=(
    "nl_rbf_small"
    "nl_comp_small"
)

methods=(
"pcmci ci_test=GPDC"
"pcmciplus ci_test=GPDC method.reset_lagged_links=True,False"
)

for data_path in "${data_paths[@]}"; do
    echo "$data_path"
    for method in "${methods[@]}"; do
        cmd4=" method.max_lag=3"   # both datasets are "small"
        echo  "$cmd$method $cmd2$data_path $cmd3$cmd4"
        eval "$cmd$method $cmd2$data_path $cmd3$cmd4"
    done
done

echo "Done"
