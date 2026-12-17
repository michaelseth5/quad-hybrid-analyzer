#!/usr/bin/env bash
# Get CUAD v1 (The Atticus Project, CC BY 4.0) into data/.
# Inside the team repo the files already sit in ../data, so reuse them; otherwise download.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
for f in CUADv1.json train_separate_questions.json test.json; do
  if [ ! -f "data/$f" ] && [ -f "../data/$f" ]; then cp "../data/$f" data/; fi
done
if [ ! -f data/train_separate_questions.json ]; then
  cd data
  curl -L -o cuad-v1.zip https://raw.githubusercontent.com/TheAtticusProject/cuad/master/data.zip
  echo "f8161d18bea4e9c05e78fa6dda61c19c846fb8087ea969c172753bc2f45b999a  cuad-v1.zip" | sha256sum -c -
  unzip -o -q cuad-v1.zip
  cd ..
fi
ls -lh data/train_separate_questions.json data/test.json
