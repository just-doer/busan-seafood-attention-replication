# inputs/

연구자가 확정하는 입력 표. git으로 관리하고, 코드는 이 폴더의 파일을 읽기만 한다 (수정·덮어쓰기 금지).

| 파일 | 내용 | 초안 생성 |
|---|---|---|
| `events.csv` | 사건 날짜 3개(방류 결정 2021-04-13, IAEA 종합 보고서 2023-07-04, 방류 개시 2023-08-24)와 공식 출처 링크·출처의 날짜 문구·확인일 | 2026-12-10 연구자 지시로 작성 (출처 확인: 총리관저, METI). 결정일 출처 불일치는 open_issues #20 |
| `product_species_map_final.csv` | 사업보고서(FY2021) 품목 묶음 → 노출 유형(exposure_class) 확정본, 77행. H2 노출도 (b)의 입력 | `python -m src.00_audit.product_species_map_draft` → `data/interim/product_species_map.csv`를 연구자가 검토해 여기에 저장 |
