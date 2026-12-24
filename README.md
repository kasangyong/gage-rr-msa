# 측정 시스템 분석 (Gage R&R)

**대시보드: https://gage-rr-msa-ka.streamlit.app**

공개된 실제 측정 데이터 두 개로 측정 시스템 분석(MSA)을 처음부터 끝까지 수행한 6시그마 프로젝트입니다. 계산은 모두 Python으로 직접 구현했고, NIST 핸드북과 Minitab 예제의 공개 출력에 숫자를 맞춰 검증했습니다.

| 데이터 | 설계 | 질문 |
|---|---|---|
| NIST 실리콘 웨이퍼 저항률 프로브 게이지 연구 | 3수준 내포 설계: 반복 → 일 → 회차, 프로브 5개, 웨이퍼 5개, 300행 | 측정 시스템이 웨이퍼 인증에 충분한가? 변동은 어디서 오고, 어느 프로브를 어떻게 보정해야 하나? |
| Cleary 외(2022) 초음파 근육 영상 분석 | 교차 설계: 평가자 3명 × 영상 12~15장 × 3회, 근육 3종 × 측정값 3종 = 9개 연구 | 영상에서 근두께·단면적·에코를 읽는 측정 시스템은 영상 사이의 차이를 구별하는가? |

## 결과 요약

**NIST 저항률 (프로브 2362, 하루 6회 평균한 보고값)**

| 지표 | 값 | 판정 (AIAG 관행) |
|---|---|---|
| 측정 SD | 0.0384 Ω·cm (반복성 60%, 일간 29%, 회차 간 11%) | |
| %Study Var (웨이퍼 5개 기준) | 1.3% | 양호 |
| ndc | 107 | 양호 |
| %Tolerance (가정 규격 100 ± 5%) | 2.3% (±1%이면 11.5%) | 양호 |
| 프로브 2362 편향 | −0.039 Ω·cm, 확장 불확도 U = 0.078 | 보정 권고 |
| 확인 표준 관리도 25회 | 추세 없음 | 관리 상태 |

- 측정 시스템은 충분합니다. 하루 반복을 6회에서 12회로 늘려도 SD는 16%만 줄어듭니다. 남는 변동은 날과 달에 따라 생기는 변동입니다
- 프로브 2362는 가장 정밀하지만 다른 프로브보다 낮게 읽습니다. 평균 편향을 보정하고, 보정의 불확도를 예산에 넣습니다

**초음파 영상 분석 (%Study Var, 1회 측정 기준)**

| | 근두께 | 단면적 | 에코 강도 |
|---|---|---|---|
| VL (외측광근) | 20.4% | 19.8% | 8.0% |
| RF (대퇴직근) | 18.5% | 10.8% | 4.8% |
| FDI (제1배측골간근) | 77.6% | 61.1% | 35.7% |

- 에코 강도는 양호하고, VL·RF 근두께·단면적은 조건부입니다. FDI는 영상 간 차이가 작고 평가자 간 차이가 커서 구별 능력이 없습니다(ndc 1~3)
- 9개 연구 모두 평가자 × 영상 교호작용이 유의합니다. 교호작용을 따로 잡지 못하는 X̄-R 방식은 9개 모두 측정 변동을 더 작게 계산합니다
- 같은 측정 횟수라면 "한 사람이 3번"보다 "세 사람이 1번씩" 재서 평균하는 편이 낫습니다
- 논문은 ICC가 대부분 0.98 이상이라 신뢰할 수 있다고 결론지었습니다. 그런데 ICC(2,k)는 평가자 3명 평균값의 신뢰도입니다. 한 사람이 한 번 잰 값으로 보면 VL·RF 근두께도 조건부 수준입니다

![NIST 측정 변동 구성](reports/figures/nist_components.png)
![초음파 9개 연구](reports/figures/plos_summary.png)

## 대시보드

Streamlit 대시보드(https://gage-rr-msa-ka.streamlit.app)에서 같은 계산을 조건을 바꿔 가며 볼 수 있습니다.

| 페이지 | 내용 |
|---|---|
| 개요 | 두 데이터의 판정 요약, 측정 변동이 반복성과 재현성 중 어디서 오는지 |
| NIST 내포 설계 | 반복 횟수·가정 규격을 바꾸면 측정 SD, %Study Var, %Tolerance, ndc가 다시 계산됨. 변동 분해, 프로브 편향·반복성, 확인 표준 관리도, 불확도 예산 |
| 교차 Gage R&R | 9개 연구 중 선택. Minitab 보고서 순서(판정 → 변동 성분 → 6종 그래프 → 세션 표), 교호작용 기준 α, 공차, 평균 방식 시뮬레이션, ANOVA 대 X̄-R, PDF 보고서·Excel AIAG 양식 내려받기 |
| 내 데이터 분석 | 부품·측정자·측정값 CSV를 올리면 같은 보고서와 같은 내려받기 |
| 계수형 일치도 | 검사원 내·간·기준 대비 일치율과 Fleiss kappa. 업로드가 없으면 가상 예시 데이터(화면에 표시) |
| 계산 검증 | 공개값 대조 결과와 맞추지 못한 항목 |

```bash
.venv/Scripts/python -m pip install -e ".[app]"
streamlit run app/dashboard.py
```

## 검증

`pytest` 63개 테스트로 다음 값과 대조합니다.

- NIST e-Handbook 2.6.1~2.6.3: level 2·3 합동 SD, 일간·회차 성분, 프로브 편향표, 불확도(u = 0.0388, ν = 42, U = 0.078), 확인 표준 관리도 한계
- Minitab "Crossed Gage R&R Study" 예제: 분산 성분, %Study Var, %Tolerance, ndc
- AIAG 상수 K1·K2·K3, 관리도 상수 d2·d3 (수치 적분)
- Cleary 외(2022) Table 2의 SEM 9개
- Fleiss·Cohen kappa 공개 예제, Minitab 계수형 예제의 SE 구조와 일치율 신뢰구간

**맞추지 못한 것**도 문서에 남겼습니다.

| 항목 | 내용 |
|---|---|
| NIST level 1 반복성 | 핸드북의 분석 페이지(mpc612)는 0.0710이고, 같은 핸드북의 불확도 예산은 0.0729입니다. 이 구현은 0.0729입니다. 0.0710을 재현하는 계산은 찾지 못했습니다 |
| 초음파 ICC | 9개 중 4개가 논문값과 다릅니다(최대 0.684 대 0.614). SEM은 9개 모두 같습니다 |
| 원본 데이터 오류 | 초음파 원본 파일의 "Rater 2" 시트에서 RF11~15 다섯 행의 열 배치가 다릅니다. 같은 파일의 합본 시트를 사용했습니다 |

자세한 내용은 [Measure](docs/phases/measure.md) 문서에 있습니다.

## 재현

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"     # macOS/Linux: .venv/bin/python
python scripts/fetch_data.py        # 원자료 md5 확인 (없는 파일만 다시 받음)
python scripts/run_measure_nist.py
python scripts/run_crossed_plos.py
python scripts/run_improve.py
pytest
```

## 구성

```
src/msa/
  io.py         데이터 로더 (md5 확인)
  nested.py     NIST 내포 설계: 합동 SD, 분산 성분, 편향, 불확도
  crossed.py    교차 Gage R&R: ANOVA 방식, X̄-R 방식, ICC(2,k)
  constants.py  d2, d3, d2*, AIAG K1·K2·K3
  attribute.py  Fleiss·Cohen kappa, 계수형 일치도 표
  spc.py        확인 표준 관리도
  charts.py     Plotly 그래프 (대시보드와 보고서 PNG 공용, Minitab 관행)
  report.py     PDF 보고서와 Excel AIAG 양식
app/            Streamlit 대시보드
scripts/        분석 실행
tests/          공개값 대조 테스트
docs/design/    사전 등록한 설계 문서
docs/phases/    Define, Measure, Analyze, Improve, Control
reports/        그림과 표
```

## 데이터 출처와 이용 조건

- **NIST/SEMATECH e-Handbook of Statistical Methods**, Section 2.6.1 "Gauge study of resistivity probes", 2.6.2 "Check standard for resistivity measurements". https://www.itl.nist.gov/div898/handbook/ 원자료 제공 Carroll Croarkin (NIST). NIST 직원의 데이터는 미국 내 저작권 보호 대상이 아니어서(17 U.S.C. §105), 원본 그대로 `data/raw/`에 넣었습니다. 이용 조건과 확인하지 못한 부분은 [data/raw/NOTICE.md](data/raw/NOTICE.md)에 있습니다
- **Cleary CJ, Nabavizadeh O, Young KL, Herda AA (2022).** Skeletal muscle analysis of panoramic ultrasound is reliable across multiple raters. *PLOS ONE* 17(5): e0267641. https://doi.org/10.1371/journal.pone.0267641 S2 File. CC BY 4.0. `data/raw/`에 원본 그대로 넣었습니다

## 한계

- NIST 웨이퍼의 실제 규격을 확인하지 못해 ±5%를 가정했습니다. 부품 변동은 웨이퍼 5개로 추정했습니다
- 측정자 효과는 회차와 겹쳐 NIST 데이터로는 평가할 수 없습니다
- 초음파의 "부품"은 이미 찍어 둔 영상이라, 촬영할 때 생기는 변동은 들어 있지 않습니다
- 계수형 일치도는 공개 조건이 분명한 실데이터를 찾지 못해 코드와 예제 검증까지만 했습니다

## 라이선스

코드는 MIT. 데이터는 각 출처의 조건을 따릅니다.

`assets/fonts/`의 Pretendard 글꼴(© 2021 Kil Hyung-jin)은 SIL Open Font License 1.1을 따르며 전문은 [assets/fonts/OFL.txt](assets/fonts/OFL.txt)에 있습니다. PDF 보고서와 서버의 그래프 이미지에 쓰려고 넣었습니다. 배포 서버에는 `packages.txt`로 나눔고딕(SIL OFL)도 설치해 그래프 이미지의 한글이 깨지지 않게 합니다.
