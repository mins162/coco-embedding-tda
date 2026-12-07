# Persistent Homology로 비교한 image·caption embedding space의 위상 구조

MTH 432 Mathematical Data Science 텀프로젝트 코드와 결과입니다.

## 보고서 초안 (HW#6 1번)

- [report/03_methodology.md](report/03_methodology.md): Methodology (방법, 가정, 데이터의 가정 충족 여부)
- [report/04_results.md](report/04_results.md): Results (표 11개, 그림 13개, H₁ 고리 검정과 hole test, CLIP 비교, 예비 결론, 한계)

## 발표 자료

- 발표 슬라이드(비공개 artifact, 17장): https://claude.ai/artifact/EeNDYR3t3y6g6ig2te6YBs
- 슬라이드용 그림: `figures/slides/` (`src/slide_figures.py`)

## 수업 주제와의 연결

| 수업 주제 | 프로젝트에서 쓰는 부분 |
|---|---|
| Topological data analysis (중심) | Vietoris–Rips filtration, $H_0$/$H_1$ barcode와 diagram, bottleneck/Wasserstein distance, Betti curve, persistence image, RTD |
| Entropy theory | persistent entropy (bar 길이 분포의 Shannon entropy) |
| Data classification | supercategory $k$-NN 분류로 "거리가 의미를 반영한다"는 가정 확인 |
| Text / Image data analysis | COCO image (ResNet-50, CLIP)와 caption (MiniLM, CLIP) embedding |

## 다시 실행하기

모든 단계는 이 Mac에서 CPU/MPS로 실행했습니다. 전체 소요 시간은 1시간 정도입니다. 대부분 permutation null의 RTD 계산에 쓰이고, 나머지는 몇 분이면 끝납니다.

```bash
cd final_project
```

```bash
.venv/bin/python src/prepare.py      # COCO 표 만들기, 500개 main sample 고정 (seed 20261203)
```

```bash
.venv/bin/python src/embed.py        # ResNet-50 / MiniLM embedding 추출 (약 1분)
```

```bash
.venv/bin/python src/test_tda_utils.py   # TDA 함수 검증 (단위원 8점, RTD 예제 등)
```

```bash
.venv/bin/python src/analysis.py     # 고정 encoder 분석 + permutation null + 안정성
```

```bash
.venv/bin/python src/align.py        # InfoNCE projection head 학습 후 재분석 (약 30초)
```

```bash
.venv/bin/python src/embed_clip.py   # CLIP ViT-B/32 image·caption embedding (약 1분)
```

```bash
.venv/bin/python src/compare_models.py   # ResNet·MiniLM·CLIP 네 공간 비교 (약 1분)
```

```bash
.venv/bin/python src/loops.py        # H1 고리: Gaussian null 검정 + 대표 cycle 그림 (약 1분)
```

```bash
.venv/bin/python src/holes.py        # 일반 통계 vs TDA, 고리 중심이 비었는지 검정, CLIP 문장 시연 (약 5분)
```

```bash
.venv/bin/python src/missing_combos.py   # 고리 80개 자동 검증: ring test, 공통 개념, 조합 문장 (약 3분, nltk WordNet 필요)
```

```bash
.venv/bin/python src/figures.py      # figures/ 아래 그림 9개 (fig1~fig9)
```

```bash
.venv/bin/python src/example_figure.py   # fig0: 소화전 사진의 image/caption 5-NN 예시
```

```bash
.venv/bin/python src/slide_figures.py    # figures/slides/ 발표용 그림
```

COCO 원본(`data/raw/`, 약 870MB)은 cocodataset.org의 `val2017.zip`과 `annotations_trainval2017.zip`에서 받았습니다. 패키지 버전은 `requirements-lock.txt`에 있습니다.

## 폴더 구성

- `src/config.py`: 경로, seed, 표본 크기
- `src/tda_utils.py`: 거리, persistent homology 요약, diagram 거리, $k$-NN overlap, merge-height 상관, $D_0$, RTD
- `src/ph_cache.py`: giotto-ph로 diagram 계산 + 캐시 (`results/diagrams/`)
- `results/`: `analysis_main.json`(주요 수치), `permutation_null.csv`, `caption_swap.csv`, `subsets.csv`, `alignment.csv`, `alignment_training_curve.csv`, `model_comparison.json`, `clip_caption_swap.csv`, `clip_subsets.csv`, `h1_gaussian_null.csv`, `h1_gaussian_summary.csv`, `loops.json`, `null_baselines.csv`, `null_baselines_z.csv`, `hole_test.csv`, `hole_summary.csv`, `hole_probe.csv`, `missing_combos_loops.csv`, `missing_combos_controls.csv`, `missing_combos_summary.csv`
- `figures/`: 보고서 그림

## 계획서(HW6)와 달라진 점

- 음성 modality는 제외했습니다.
- 계획서에 예시로 든 caption("A man on a skateboard with a dog outside.")은 image 324158의 다른 caption입니다. 이번 분석에서는 annotation id 순서의 첫 caption을 caption 0으로 썼고, caption 1~4로 바꾼 결과도 함께 보고합니다.
- Alignment용 projection head는 main sample과 겹치지 않는 4,000개 image로만 학습했습니다.
- 대응 관계를 보는 위상 지표로 RTD와 그 $H_0$ 부분($D_0$)을 추가했습니다.
- 결과가 encoder 선택 때문인지 확인하려고 CLIP ViT-B/32 비교를 추가했습니다.

## 저장소에 없는 것

- `data/`: COCO 원본(`data/raw`)과 embedding 파일(`*.npz`)은 용량 때문에 올리지 않았습니다. `src/prepare.py` → `src/embed.py` → `src/embed_clip.py` 순서로 다시 만들 수 있습니다.
- `report/`: 과제 제출용 보고서 원고.
