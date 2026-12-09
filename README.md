# KOSPI · KOSDAQ Swing Scanner

KRX(코스피·코스닥) 보통주 대상 멀티-트랙(Track A~E) + 멀티-타임프레임(1W/1D/5m) 자동 스윙 스캐너 및 오답노트·자동학습 파이프라인입니다.

## 아키텍처 개요
- **데이터 프로바이더 (`providers/`)**: 한국투자증권 KIS Open API(1일 1회 암호화 토큰 캐시 + 자동 백오프) 및 Naver/KIND/PyKRX 다중 폴백.
- **기술 지표 · MTF (`indicators/technicals.py`)**: 일봉 VCP/TTM Squeeze/CVD/PPO/RSI/KDJ, 주봉(1W) 추세·피뢰침·폭락 필터, 장중(1m→5m/15m) VWAP·MSS 검증.
- **전략 엔진 (`strategies/`, `risk/`)**:
  - 공통 관문(유동성·회전율·등락률·윗꼬리·이격도·상대강도)
  - Track A(VCP·TTM), Track B(기준봉 눌림목·S-R Flip), Track C(바닥 매집·Fib 반등), Track E(SFP 스프링 반전), Track D(자동학습 패턴/동적 DNA)
  - KRX 호가단위 및 R:R 기하학 검증(`risk/krx_tick.py`, `risk/rr_geometry.py`)
- **자동운영 · 학습 (`engines/`, `.github/workflows/`)**:
  - 평일 `07:38~21:05 KST` 4교대 연속 스캔 + `15:00` 종가 브리핑 (`scan.yml`)
  - 장 마감 오답노트(경로 기반 손절 우선 MFE/MAE) + TOP 20 역추적 + 적응형 파라미터 자동학습 (`analyze.yml`)
  - 금요일 주간 성과 리포트 (`weekly_report.yml`)

## 보안 및 환경 변수 설정
공개 저장소 코드에는 중립 기본값만 유지하며, 모든 인증 정보와 실전 전략 임계값은 `.env`(로컬) 또는 GitHub Repository Secrets로 주입합니다. 템플릿은 `.env.example`을 참고하세요.

- `KIS_APP_KEY`, `KIS_APP_SECRET`: 한국투자증권 Open API 인증 키
- `KOSPI_TELEGRAM_TOKEN`, `KOSPI_TELEGRAM_CHAT_ID`: 텔레그램 알림 봇
- `KOSPI_STRATEGY_PARAMS_JSON`: 실전 전략 임계값 오버라이드 JSON (선택)

## 테스트 실행
```bash
pip install -r requirements.txt
pytest -v
python -m tests.test_replay --synthetic
```
