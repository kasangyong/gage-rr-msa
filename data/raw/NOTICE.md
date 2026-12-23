# 원자료 출처와 이용 조건

이 폴더의 파일은 모두 원본 그대로이며 수정하지 않았다. md5는 `src/msa/io.py`에 있고, 읽을 때마다 확인한다.
저장소의 MIT 라이선스는 코드에만 적용된다. 아래 데이터는 각 출처의 조건을 따른다.

## NIST 저항률 데이터: MPC61.DAT, MPC61A.DAT, MPC62.DAT

- 출처: National Institute of Standards and Technology (NIST). NIST/SEMATECH e-Handbook of Statistical Methods,
  Section 2.6.1 "Gauge study of resistivity probes", Section 2.6.2 "Check standard for resistivity measurements".
  https://www.itl.nist.gov/div898/handbook/ , doi:10.18434/M32189
- 원 주소: https://www.itl.nist.gov/div898/handbook/datasets/MPC61.DAT (MPC61A.DAT, MPC62.DAT 동일 경로)
- 파일 머리말: "Data is from Carroll Croarkin" (NIST)
- 이용 조건 (2026-12-23 확인, https://www.nist.gov/copyrights-disclaimers 및
  https://www.nist.gov/open/copyright-fair-use-and-licensing-statements-srd-data-software-and-technical-series-publications):
  - NIST 직원이 만든 데이터·저작물은 17 U.S.C. §105에 따라 일반적으로 미국 내 저작권 보호 대상이 아니다
  - 저작권 표시가 없는 NIST 사이트의 정보는 공공 정보로서 배포·복제할 수 있다
  - NIST를 데이터 출처로 명시할 것을 요청한다. 수정한 경우 수정 사실을 표시해야 한다
  - 데이터는 "AS IS"로 제공되며 NIST는 어떤 보증도 하지 않는다
- 확인하지 못한 것: 핸드북 자체의 면책 페이지(disclaim.htm)는 다른 주소로 넘어가 읽지 못했다. 공동 제작자인 SEMATECH의 권리에 대한 문구는 찾지 못했다. 세 파일은 NIST 직원의 측정 데이터이고 저작권 표시가 없어, 위 NIST 조건에 따라 넣었다

## 초음파 영상 분석 데이터: cleary2022_pone0267641_S2.xlsx

- 출처: Cleary CJ, Nabavizadeh O, Young KL, Herda AA (2022). Skeletal muscle analysis of panoramic ultrasound is
  reliable across multiple raters. PLOS ONE 17(5): e0267641. https://doi.org/10.1371/journal.pone.0267641 , S2 File
- 라이선스: Creative Commons Attribution 4.0 (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/
- 알려진 문제: "Rater 2" 시트의 RF11~RF15 다섯 행은 열 배치가 다르다. 분석은 같은 파일의 "All USR-combined" 시트를 쓴다(docs/phases/measure.md 1.2절)
