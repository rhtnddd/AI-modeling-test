# 국가기술자격 시험접수 몰림 분석 (인공지능 모델링 2학기 프로젝트)

한국산업인력공단 국가기술자격 시험접수 현황(합성데이터)으로 종목별 접수 몰림 정도를 분석합니다.

## 1. 준비물

- Python 3.10 이상
- 데이터: 공공데이터포털 「한국산업인력공단\_국가기술자격 시험접수 현황(합성데이터)」 CSV
  - 내려받은 파일 이름을 `exam.csv`로 바꿔서 `data/raw/` 폴더에 넣습니다.

## 2. 폴더 구조

```
CLAUDE.md          # Claude Code 작업 규칙
README.md
requirements.txt
data/
  raw/exam.csv     # 원본 데이터 (직접 넣기, 수정 금지)
  split/           # 실행하면 자동 생성
src/
  00_check_data.py # 데이터 크기·열·결측·상태값 확인
  preprocess.py    # 전처리 Pipeline (로그 변환 → IQR 클리핑), Train에만 fit
  01_split.py      # 시간 기준 분할 + 종목별 특성 + 결측·이상치 처리
  02_eda.py        # 탐색 그래프 2개
  03_cluster_compare.py # 스케일링 전후 + 군집 알고리즘 4개 비교
  04_k_search.py   # k 탐색 (엘보, Train·Valid 실루엣)
  05_profile.py    # 최종 모델(KMeans k=4) 군집 프로필 + PCA 산점도
  06_k_profile_check.py # k=2·3·4 군집 프로필 비교
  07_stability.py  # random_state 안정성 확인
  08_scoreboard_plot.py # 순위표 막대그래프
results/           # 실행하면 자동 생성 (그래프, 전처리 기준값)
ai_log.md          # 요청별 예상 → 결과 기록
data_card.md       # 데이터 카드
```

## 3. 설치

저장소 맨 위 폴더에서 터미널을 열고 실행합니다.

```bash
# (선택) 가상환경 만들기
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux (python 명령이 없으면 python3 사용)
source .venv/bin/activate

# 라이브러리 설치
pip install -r requirements.txt
```

설치가 됐는지 확인:

```bash
python -c "import pandas, numpy, matplotlib, sklearn; print('OK')"
```

## 4. 실행 순서

**반드시 저장소 맨 위 폴더에서** 아래 순서대로 실행합니다. (`src/` 안에서 실행하면 경로를 찾지 못합니다.)

```bash
python src/00_check_data.py data/raw/exam.csv   # 1) 데이터 확인
python src/01_split.py                          # 2) 분할 + 특성 + 결측·이상치 처리
python src/02_eda.py                            # 3) 탐색 그래프
python src/03_cluster_compare.py                # 4) 스케일링 전후 + 알고리즘 비교
python src/04_k_search.py                        # 5) k 탐색
python src/05_profile.py                         # 6) 군집 프로필 + PCA 산점도
python src/06_k_profile_check.py                 # 7) k=2·3·4 프로필 비교
python src/07_stability.py                       # 8) random_state 안정성 확인
python src/08_scoreboard_plot.py                 # 9) 순위표 막대그래프
```

## 5. 실행 결과

| 단계        | 만들어지는 파일                          | 내용                              |
| ----------- | ---------------------------------------- | --------------------------------- |
| 01_split.py | `data/split/{train,valid,test}_rows.csv` | 접수 1건 단위 분할 결과           |
|             | `data/split/{train,valid,test}.csv`      | 종목 1개 단위 특성 3개 (전처리 전, 군집 입력) |
|             | `results/preprocess_params.json`         | Train에서 구한 IQR 클리핑 경계값  |
|             | `results/train_preprocessed.csv`         | Train에 Pipeline을 적용한 결과 (검증용) |
| 02_eda.py   | `results/eda1_hourly.png`                | 시간대별 접수 건수                |
|             | `results/eda2_feature_map.png`           | 종목별 10시대 비율 vs 최다일 비율 |
| 03_cluster_compare.py | `results/scoreboard.csv`       | 실험 8개의 Train·Valid 실루엣 점수 |
|             | `results/cluster_labels_{train,valid}.csv` | 실험별 종목의 군집 번호 (검증용) |
| 04_k_search.py | `results/k_search.csv`, `k_elbow.png`, `k_silhouette.png` | k=2~10 WCSS·실루엣 |
| 05_profile.py | `results/cluster_profile.csv`, `cluster_centers.csv`, `final_labels_{train,valid}.csv`, `cluster_pca.png` | 군집별 프로필, 종목별 군집 번호, PCA 산점도 |
| 06_k_profile_check.py | `results/k_profile_compare.csv` | k=2·3·4 Train 군집 프로필 |
| 07_stability.py | `results/stability.csv` | random_state별 ARI·군집별 유지율 |
| 08_scoreboard_plot.py | `results/scoreboard_bar.png` | 실험 8개 Train·Valid 실루엣 막대그래프 |

검증용 기준 숫자 (같은 데이터로 실행하면 똑같이 나와야 합니다):

- 분할: Train 60,294건 / Valid 32,728건 / Test 6,978건
- 30건 이상 종목: Train 205개 / Valid 138개 / Test 35개
- 10시대 접수 비율(Train): 32.0%
- 오픈시간대_비율과 최다일_비율의 상관계수(Train): -0.309

## 6. 설정 바꾸기

`src/01_split.py` 맨 위의 값을 바꾸면 됩니다.

| 변수        | 기본값       | 뜻                              |
| ----------- | ------------ | ------------------------------- |
| `TRAIN_END` | `2025-07-01` | 이 날짜 전까지 Train            |
| `VALID_END` | `2025-10-01` | 이 날짜 전까지 Valid, 이후 Test |
| `OPEN_HOUR` | `10`         | '열리자마자'로 볼 시간대        |
| `MIN_COUNT` | `30`         | 이 건수 미만 종목은 제외        |

## 7. 자주 나는 오류

| 오류                                            | 해결                                                                                                        |
| ----------------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| `ModuleNotFoundError: No module named 'pandas'` | `pip install -r requirements.txt` 다시 실행. 가상환경을 켰는지 확인                                         |
| `FileNotFoundError: data/raw/exam.csv`          | 파일 이름이 `exam.csv`인지, 저장소 맨 위에서 실행했는지 확인                                                |
| 그래프의 한글이 □□로 깨짐                       | Windows는 맑은 고딕, macOS는 AppleGothic이 자동 적용됨. Linux는 `sudo apt install fonts-nanum` 후 다시 실행 |
| `UnicodeDecodeError`                            | `00_check_data.py`로 인코딩을 확인 (cp949일 수 있음)                                                        |

## 8. 테스트한 환경

Python 3.11.9, pandas 3.1.2, numpy 2.4.6, matplotlib 3.11.2, scikit-learn 1.9.1 (macOS)
→ 수업 환경 버전과 다르면 `requirements.txt`를 수업 버전으로 고정하고 다시 실행해 숫자가 같은지 확인하세요.
