#!/bin/sh
set -eu
REV=0e9d1f9b61772905c9f7997b527f221dc7800fc9
if [ ! -d upstream/.git ]; then
 git init upstream
 git -C upstream remote add origin https://github.com/luckyrobots/g1-manipulation-challenge
 git -C upstream fetch --depth 1 origin "$REV"
fi
git -C upstream checkout "$REV" -- g1.xml assets README.md scene.xml
uv sync --frozen
