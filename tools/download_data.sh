#!/usr/bin/env bash
# Download the datasets of the study into $GEOCV_DATA/<dataset>/ and verify them.
#
#   tools/download_data.sh [burn_scars] [flair2]                      GEO-Bench-2 tortillas (the main grid)
#   tools/download_data.sh cloudsen12 | spacenet2 | kuro_siwo        GEO-Bench-2 tortillas of the extension (D2, D5, D6)
#   tools/download_data.sh chesapeake | enviroatlas | dfc2020 | openearthmap | cloudsen12_real | kuro_siwo_real
#                                                                     raw archives of the extension (D1, D4, D3, D7, real layers)
#   tools/download_data.sh --manifest                                 re-write configs/manifest.json after a download
#
# Idempotent; safe to re-run. With no argument the two main-grid datasets are fetched (unchanged behaviour).
#
# GEO-Bench-2 tortillas: the expected `sha256str` values come from geobench_v2's dataset classes (
# geobench_v2.datasets.GeoBench*; copied from the HF LFS metadata, not
# typed by hand). On a mismatch the HF Hub API is asked for the file's LFS sha256: if the local file matches it, the table
# is stale (the dataset was re-uploaded) and the file is accepted with a loud warning instead of being re-downloaded
# again and again.
#
# Raw extension archives: each function prints the exact
# commands, downloads what needs no registration, verifies the archive against the sha256 recorded in
# configs/datasets/raw_sha256.txt (empty until the first download; a missing line is reported, never guessed),
# and leaves the chip build (`python -I -m geocv.data.<name> build`) to the master. Archives that need a registration or a
# licence acceptance (OpenEarthMap xBD images: xview2.org; DFC2020: IEEE DataPort login; Chesapeake: LILA, no login but
# 11 GB; EnviroAtlas: Zenodo, no login; Kuro Siwo annotations: GitHub) are listed as MANUAL STEP and the function exits 2.
# The GB10 runs nothing above 5 GB: every extension archive is above it, so this script downloads on the
# master only; the functions still run their checks anywhere.
set -uo pipefail
export HF_HOME=${HF_HOME:-$HOME/hf}
export HF_XET_CHUNK_CACHE_SIZE_BYTES=0
ROOT=${GEOCV_DATA:-$HOME/data/geocv}
RAW=${GEOCV_RAW:-$HOME/data/geocv_raw}
REPO=$(cd "$(dirname "$0")/.." && pwd)
RAW_SHA_FILE=$REPO/configs/datasets/raw_sha256.txt
declare -A FILE=( [burn_scars]=geobench_burn_scars.tortilla [flair2]=geobench_flair2.tortilla
                  [cloudsen12]=geobench_cloudsen12.tortilla [spacenet2]=geobench_spacenet2.tortilla
                  [kuro_siwo]=geobench_kuro_siwo.tortilla )
# geobench_v2 `sha256str` per dataset class (ds_burn_scars.py / ds_flair2.py; GeoBenchCloudSen12 / GeoBenchSpaceNet2 /
# GeoBenchKuroSiwo of geobench_v2 0.x as installed 2026-11-08). HF repo ids: aialliance/<dataset>.
declare -A SHA=(
  [burn_scars]=9f865e72bc4aeb657ee03be167a093f80ee92403ccb2c23b4d19be1189e442aa
  [flair2]=96d18b1e7673fa2233145d69fd67db530c53bf68027b30466f7c94fd456df689
  [cloudsen12]=16b3c03d7b15cf42f6ef0cee6d453b6ad8ebbe7744674c4b58657511f7f5d0c0
  [spacenet2]=e48e57654c1755a6b1c79bcfe172035a27b815ebe1738d1ce95d96d5c37214b6
  [kuro_siwo]=4830fe6f23bf9750dee0c765850724b55026bf5d47cb67162d3ef7dcb04c3bbd
)
# Approximate sizes (GB) for the pre-flight disk check (HF LFS metadata, 2026-11-08).
declare -A GB=( [burn_scars]=5.5 [flair2]=5.4 [cloudsen12]=10 [spacenet2]=44 [kuro_siwo]=7.6
                [chesapeake]=11 [enviroatlas]=12 [dfc2020]=12 [openearthmap]=9.2 [cloudsen12_real]=2 [kuro_siwo_real]=1 )
rc=0

hf_lfs_sha() {  # repo file -> LFS sha256 or empty
  python3 - "$1" "$2" <<'PY' 2>/dev/null
import sys
try:
    from huggingface_hub import HfApi
    info = HfApi().get_paths_info(sys.argv[1], [sys.argv[2]], repo_type="dataset")
    lfs = getattr(info[0], "lfs", None) if info else None
    print(lfs.sha256 if lfs is not None and getattr(lfs, "sha256", None) else "")
except Exception:
    print("")
PY
}

check_file() {  # ds path -> 0 ok (table or LFS), 1 mismatch
  local ds=$1 f=$2 got lfs
  got=$(sha256sum "$f" | cut -d' ' -f1)
  [ "$got" = "${SHA[$ds]}" ] && return 0
  lfs=$(hf_lfs_sha "aialliance/$ds" "${FILE[$ds]}")
  if [ -n "$lfs" ] && [ "$got" = "$lfs" ]; then
    echo "$ds: WARNING: sha256 table in $0 (${SHA[$ds]}) is stale but the file equals the HF LFS sha256;"
    echo "$ds: accepting the file. Update SHA[$ds] in tools/download_data.sh (and ds_$ds.py) to $got."
    return 0
  fi
  echo "$ds: SHA MISMATCH local=$got expected=${SHA[$ds]} hf_lfs=${lfs:-unknown}"
  return 1
}

free_gb() { df -BG --output=avail "$1" | tail -1 | tr -dc '0-9'; }

need_space() {  # dataset dir -> warn when the free space is below the archive size + 20 %
  local ds=$1 dir=$2 need
  need=$(python3 -c "print(int(${GB[$ds]} * 1.2) + 1)")
  if [ "$(free_gb "$dir")" -lt "$need" ]; then
    echo "$ds: not enough free space under $dir (need about ${need} GB)"; return 1
  fi
}

write_manifest() {  # configs/manifest.json after a download (sha256 of every dataset file the workers verify)
  ( cd "$REPO" && python -I -m geocv.manifest --out configs/manifest.json --data "$ROOT" --no-weights ) \
    && echo "manifest: configs/manifest.json rewritten" || { echo "manifest: FAILED"; return 1; }
}

download_tortilla() {  # GEO-Bench-2 datasets: hf download + sha check + manifest entry
  local ds=$1 f d
  f=${FILE[$ds]}; d=$ROOT/$ds; mkdir -p "$d"
  if [ -f "$d/$f" ] && check_file "$ds" "$d/$f"; then
    echo "$ds: already present and verified"; return 0
  fi
  need_space "$ds" "$d" || return 1
  echo "[$(date +%H:%M:%S)] $ds: downloading $f (about ${GB[$ds]} GB from hf:aialliance/$ds)"
  hf download "aialliance/$ds" "$f" --repo-type dataset --local-dir "$d" || hf download "aialliance/$ds" "$f" --repo-type dataset --local-dir "$d" || { echo "$ds: download failed"; return 1; }
  rm -rf "$d/.cache"
  if check_file "$ds" "$d/$f"; then echo "[$(date +%H:%M:%S)] $ds: OK $(du -h "$d/$f" | cut -f1)"; else return 1; fi
}

raw_sha_expected() {  # name -> recorded sha256 of a raw archive, or empty
  [ -f "$RAW_SHA_FILE" ] || return 0
  awk -v n="$1" '$2 == n {print $1}' "$RAW_SHA_FILE"
}

verify_raw() {  # name path -> compares with configs/datasets/raw_sha256.txt; records the sha on first sight
  local name=$1 f=$2 got exp
  [ -f "$f" ] || { echo "$name: $f missing"; return 1; }
  got=$(sha256sum "$f" | cut -d' ' -f1)
  exp=$(raw_sha_expected "$name")
  if [ -z "$exp" ]; then
    echo "$got  $name" >> "$RAW_SHA_FILE"
    echo "$name: recorded sha256 $got in $RAW_SHA_FILE (first download; commit it)"; return 0
  fi
  [ "$got" = "$exp" ] && { echo "$name: verified"; return 0; }
  echo "$name: SHA MISMATCH local=$got recorded=$exp"; return 1
}

manual_step() { echo "MANUAL STEP ($1): $2"; return 2; }

download_chesapeake() {  # D1: LILA BC CVPR 2019 release, Delaware tiles (no registration, CDLA-P 1.0 / public domain NAIP)
  local d=$RAW/chesapeake_cvpr; mkdir -p "$d"
  cat <<EOF
chesapeake (D1): LILA BC 'Chesapeake Land Cover' CVPR 2019 release, Delaware subset (~11 GB), no registration.
  source  https://lila.science/datasets/chesapeakelandcover
  cmd     azcopy copy "https://lilablobssc.blob.core.windows.net/lcmcvpr2019/cvpr_chesapeake_landcover/de_1m_2013_extended-debuffered-*_tiles" "$d" --recursive
          (or: python -I -c "from torchgeo.datasets import ChesapeakeCVPR; ChesapeakeCVPR('$d', splits=['de-train','de-val','de-test'], layers=['naip-new','lc','nlcd'], download=True)")
  build   python -I -m geocv.data.chesapeake build --raw $d --out $ROOT/chesapeake --state de
  pair    python -I -m geocv.noise.real_pairs build --dataset chesapeake --condition nlcd
EOF
  need_space chesapeake "$d" || return 1
  if ls "$d"/de_1m_*_extended-debuffered-train_tiles/*_lc.tif >/dev/null 2>&1; then
    echo "chesapeake: raw tiles present under $d"; return 0
  fi
  if command -v azcopy >/dev/null; then
    azcopy copy "https://lilablobssc.blob.core.windows.net/lcmcvpr2019/cvpr_chesapeake_landcover/de_1m_2013_extended-debuffered-*_tiles" "$d" --recursive || { echo "chesapeake: azcopy failed"; return 1; }
  else
    python -I - "$d" <<'PY' || { echo "chesapeake: torchgeo download failed"; return 1; }
import sys
from torchgeo.datasets import ChesapeakeCVPR
ChesapeakeCVPR(sys.argv[1], splits=["de-train", "de-val", "de-test"], layers=["naip-new", "lc", "nlcd"], download=True, checksum=True)
PY
  fi
  echo "chesapeake: raw download done; run the build command above on the master"
}

download_enviroatlas() {  # D4: Zenodo 10.5281/zenodo.5778193 (CC BY 4.0, no registration, 11.8 GB)
  local d=$RAW/enviroatlas; mkdir -p "$d"
  cat <<EOF
enviroatlas (D4): Rolf et al. 2022, Zenodo record 5778193 (CC BY 4.0, ~11.8 GB), no registration.
  cmd     python -I -c "from torchgeo.datasets import EnviroAtlas; EnviroAtlas('$d', download=True, checksum=True)"
  build   python -I -m geocv.data.enviroatlas build --raw $d --out $ROOT/enviroatlas
  pair    python -I -m geocv.noise.real_pairs build --dataset enviroatlas --condition nlcd
EOF
  need_space enviroatlas "$d" || return 1
  if [ -d "$d/enviroatlas_lotp" ]; then echo "enviroatlas: raw tiles present under $d"; return 0; fi
  python -I - "$d" <<'PY' || { echo "enviroatlas: torchgeo download failed"; return 1; }
import sys
from torchgeo.datasets import EnviroAtlas
EnviroAtlas(sys.argv[1], download=True, checksum=True)
PY
  verify_raw enviroatlas_zip "$d/enviroatlas_lotp.zip" || true
  echo "enviroatlas: raw download done; run the build command above on the master"
}

download_dfc2020() {  # D3: IEEE DataPort 10.21227/rha7-m332 (CC BY 4.0) needs an IEEE account: manual step
  local d=$RAW/dfc2020; mkdir -p "$d"
  # the DataPort page serves the validation set as four zips (s1/s2/lc/dfc_validation.zip), the test
  # LABELS as dfc_0.zip + lc_0.zip, and the test IMAGES only inside DFC_Public_Dataset.zip (the post-contest release of
  # all 6,114 patches by season and scene). The builder recovers the test set from the public release by raster match.
  local -a zips=(DFC_Public_Dataset.zip s2_validation.zip s1_validation.zip lc_validation.zip dfc_validation.zip dfc_0.zip lc_0.zip)
  cat <<EOF
dfc2020 (D3): IEEE GRSS DFC2020, CC BY 4.0. source https://ieee-dataport.org/open-access/ieee-grss-2020-data-fusion-contest
  after login download into $d: ${zips[*]}  (about 12 GB), then:
  verify  tools/download_data.sh dfc2020     (records / checks sha256 in configs/datasets/raw_sha256.txt)
  unpack  cd $d && unzip -q DFC_Public_Dataset.zip && mkdir -p ROIs0000_validation/dfc_validation \
          && unzip -q dfc_validation.zip -d ROIs0000_validation/dfc_validation \
          && for k in s1 s2 lc; do unzip -q \${k}_validation.zip -x '__MACOSX/*' -d ROIs0000_validation; done
  build   python -I -m geocv.data.dfc2020 build --raw $d --out $ROOT/dfc2020 --n-test 2000
  pair    python -I -m geocv.noise.real_pairs build --dataset dfc2020 --condition modis
EOF
  local ok=1 z
  for z in "${zips[@]}"; do [ -f "$d/$z" ] || ok=0; done
  if [ $ok = 1 ]; then
    local rc=0
    for z in "${zips[@]}"; do verify_raw "dfc2020_${z%.zip}" "$d/$z" || rc=1; done
    return $rc
  fi
  manual_step dfc2020 "log in to IEEE DataPort (free IEEE account) and download the DFC2020 archives into $d"
}

download_openearthmap() {  # D7: Zenodo 10.5281/zenodo.7223446 (9.1 GB, per-source licences); xBD images: xview2.org
  local d=$RAW/openearthmap; mkdir -p "$d"
  cat <<EOF
openearthmap (D7): Zenodo record 7223446, OpenEarthMap.zip (~9.1 GB; labels CC BY 4.0 / CC BY-NC-SA 4.0 by source image).
  cmd     wget -c -O $d/OpenEarthMap.zip "https://zenodo.org/records/7223446/files/OpenEarthMap.zip?download=1"
  unpack  unzip -q $d/OpenEarthMap.zip -d $d        (gives OpenEarthMap_wo_xBD/<region>/{images,labels} + train/val/test.txt)
  xBD     the xBD-sourced images are NOT in the zip: register at https://xview2.org, download the xBD tier-1 imagery and run
          the release's xbd_image_copy script; the build reads the zip without them and skips the listed xBD tiles.
  build   python -I -m geocv.data.openearthmap build --raw $d --out $ROOT/openearthmap
EOF
  need_space openearthmap "$d" || return 1
  if [ -d "$d/OpenEarthMap_wo_xBD" ]; then echo "openearthmap: raw folder present under $d"; return 0; fi
  if [ ! -f "$d/OpenEarthMap.zip" ]; then
    wget -c -O "$d/OpenEarthMap.zip" "https://zenodo.org/records/7223446/files/OpenEarthMap.zip?download=1" || { echo "openearthmap: download failed"; return 1; }
  fi
  verify_raw openearthmap_zip "$d/OpenEarthMap.zip" || return 1
  unzip -q "$d/OpenEarthMap.zip" -d "$d" || { echo "openearthmap: unzip failed"; return 1; }
  echo "openearthmap: raw unpacked; run the build command above on the master"
  manual_step openearthmap_xbd "xview2.org registration for the xBD-sourced images (optional; the build runs without them)"
}

download_cloudsen12_real() {  # D2 real layer: s2cloudless masks of the CloudSEN12 release, matched by ROI id (CC0)
  local d=$RAW/cloudsen12_real; mkdir -p "$d"
  cat <<EOF
cloudsen12_real (D2 pair): the algorithmic masks of the CloudSEN12 release (CC0), hf:tacofoundation/cloudsen12 (taco format),
  high-quality L1C subset (10,000 ROIs x 509 px). The GB-2 tortilla keeps the ROI id in its sample id, so the s2cloudless
  layer of each GB-2 train / validation patch is read by ROI id and written to $d/<tile_id>.npy.
  cmd     hf download tacofoundation/cloudsen12 --repo-type dataset --include "cloudsen12-l1c/*" --local-dir $d/taco
  align   python -I -m geocv.data.cloudsen12_real --src-dir $d/taco --out $d/s2cloudless
  pair    python -I -m geocv.noise.real_pairs build --dataset cloudsen12 --condition s2cloudless --weak-dir $d/s2cloudless
EOF
  echo "cloudsen12_real: the release is 248 GB (L1C parts 95 GB): do NOT download it; the alignment script streams the mask columns of the 1,250 GB-2 ROIs with tacoreader"
}

download_kuro_siwo_real() {  # D6 real layer: Copernicus EMS activation polygons (Orion-AI-Lab/KuroSiwo-annotations)
  local d=$RAW/kuro_siwo_real; mkdir -p "$d"
  cat <<EOF
kuro_siwo_real (D6 pair): the CEMS activation polygons the Kuro Siwo experts started from.
  source  https://github.com/Orion-AI-Lab/KuroSiwo (annotations folder) and the CEMS activation vectors (EMSR ids per event,
          https://emergency.copernicus.eu/mapping/list-of-activations-rapid, public, no login)
  cmd     git clone --depth 1 https://github.com/Orion-AI-Lab/KuroSiwo $d/KuroSiwo
  align   python -I -m geocv.data.kuro_siwo_real --kurosiwo $d/KuroSiwo --out $d/cems
  pair    python -I -m geocv.noise.real_pairs build --dataset kuro_siwo --condition cems --weak-dir $d/cems
EOF
  manual_step kuro_siwo_real "confirm the Kuro Siwo licence (MIT in the repo, CC BY in the README, CC BY 4.0 on HF)"
}

if [ "${1:-}" = "--manifest" ]; then write_manifest; exit $?; fi
DS=("$@"); [ ${#DS[@]} -eq 0 ] && DS=(burn_scars flair2)
for ds in "${DS[@]}"; do
  case "$ds" in
    burn_scars|flair2|cloudsen12|spacenet2|kuro_siwo) download_tortilla "$ds" || rc=1 ;;
    chesapeake|enviroatlas|dfc2020|openearthmap|cloudsen12_real|kuro_siwo_real) "download_$ds"; r=$?; [ $r -eq 2 ] && rc=2 || { [ $r -ne 0 ] && rc=1; } ;;
    *) echo "unknown dataset $ds"; rc=1 ;;
  esac
done
echo "DATA_END rc=$rc"; exit $rc
