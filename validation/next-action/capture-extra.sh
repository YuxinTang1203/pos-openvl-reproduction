set -e
base=$(cd "$(dirname "$0")" && pwd)
cd "$base/../../../RoboDojo"
source ../.robodojo-tools/miniforge3/etc/profile.d/conda.sh
conda activate RoboDojo
export OMNI_KIT_ACCEPT_EULA=YES
export PYTHONPATH="$base/../../source/src:$PWD:$PWD/XPolicyLab:$PWD/src:${PYTHONPATH:-}"
for task in pour_liquid_into_cup press_by_number; do
 for layout in 1 2; do
  dir="$base/$task-$layout"
  mkdir -p "$dir"
  if test -s "$dir/home.json"; then continue; fi
  python -u "$base/../active-mug-views/capture.py" --headless --enable_cameras --out "$dir" --layout "$layout" --task "$task" --stage home > "$dir/home-simulator.log" 2>&1
  test -s "$dir/home.json"
 done
done
