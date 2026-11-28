#!/usr/bin/env bash
# 下载并解压 CBETA 全部 15 部大乘与禅观经论纯文本数据至 data/ 目录
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${DATA_DIR:-${PROJECT_ROOT}/data}"

mkdir -p "${DATA_DIR}"
cd "${DATA_DIR}"

for id in T0945 T0670 T0842 T0235 T2008 T1666 T0262 T0276 T0277 T1509 T1915 T1929 T1911 T0374 T0375; do
    echo "[download] ${id}.txt.zip ..."
    curl -fSL -o "${id}.txt.zip" "https://cbdata.dila.edu.tw/stable/download/text/${id}.txt.zip"
    mkdir -p "${id}"
    unzip -oq "${id}.txt.zip" -d "${id}"
    rm -f "${id}.txt.zip"
done

echo "[done] All 15 CBETA texts downloaded and extracted to ${DATA_DIR}"
