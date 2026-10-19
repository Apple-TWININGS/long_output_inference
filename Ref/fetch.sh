#!/usr/bin/env bash
# fetch.sh — 重新下载被引论文的 PDF 到 Ref/（这些 PDF 不入库，见 Ref/README.md）
set -u
cd "$(dirname "$0")" || exit 1

dl () {   # dl <输出文件名> <URL>
  if [ -s "$1" ]; then echo "  跳过（已存在）: $1"; return 0; fi
  echo "  下载 $1"
  curl -sSL --fail -o "$1" "$2" || { echo "  失败: $1"; rm -f "$1"; return 1; }
}

echo "=== 从 arXiv 下载（6 篇）==="
dl "2309.06180v1.pdf" "https://arxiv.org/pdf/2309.06180v1"
dl "2403.02310v3.pdf" "https://arxiv.org/pdf/2403.02310v3"
dl "2311.18677v2.pdf" "https://arxiv.org/pdf/2311.18677v2"
dl "2407.00079v5.pdf" "https://arxiv.org/pdf/2407.00079v5"
dl "2205.14135v2.pdf" "https://arxiv.org/pdf/2205.14135v2"

echo "=== 从 USENIX 下载（Orca / DistServe，arXiv 上没有正式版）==="
dl "osdi22-yu.pdf"          "https://www.usenix.org/system/files/osdi22-yu.pdf"
dl "osdi24-zhong-yinmin.pdf" "https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf"

echo "=== FlashAttention 正式版（NeurIPS 论文集）==="
dl "NeurIPS-2022-flashattention.pdf" \
   "https://proceedings.neurips.cc/paper_files/paper/2022/file/67d57c32e20fd0a7a302cb81d36e40d5-Paper-Conference.pdf"

echo
echo "=== 结果 ==="
ls -la *.pdf 2>/dev/null | awk '{printf "  %7.2f MB  %s\n", $5/1048576, $9}'
echo "（Ref/*.pdf 已被 .gitignore 排除，不会进仓库）"
