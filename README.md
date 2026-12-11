# Agentic Vault Decision Router

<div align="center">
  <a href="https://github.com/Technoetic/agentic-vault-decision-router/releases/tag/v0.5.0"><img src="docs/art/release.svg" alt="v0.5.0 릴리스"></a>
  <a href="docs/installation.md"><img src="docs/art/python.svg" alt="Python 3.10 이상 설치 안내"></a>
  <a href="https://github.com/Technoetic/agentic-vault-decision-router/actions/workflows/test.yml"><img src="docs/art/checks.svg" alt="GitHub Actions 테스트 결과"></a>
</div>

![Decision Router — Claude Code, Codex, Antigravity의 프롬프트를 판단과 도구 검색으로 연결합니다.](docs/art/hero.svg)

평소처럼 프롬프트를 입력하면 **문서 작성에는 Jev가 작업 유형을 판단하고, 일정 조회에는 OpenToolSearch가 쓸 만한 도구를 찾습니다.** 결과를 받은 Claude Code, Codex 또는 Antigravity CLI(`agy`)가 원래 작업을 이어갑니다. [Agentic Vault](https://github.com/Technoetic/agentic-vault)와 함께 설치하는 플러그인이며, 별도 슬래시 명령 없이 작동합니다.

**호스트별 설치**　[Claude Code](docs/installation.md#claude-code) · [Codex CLI](docs/installation.md#codex-cli) · [Antigravity CLI](docs/installation.md#antigravity-cli)

> [!IMPORTANT]
> v0.2.0부터 다섯 모델에 필요한 키는 **`BIZROUTER_API_KEY` 하나**입니다. Python 3.10 이상과 표준 라이브러리를 사용합니다. 호스트를 시작할 환경에 키를 설정하고, Codex는 <kbd>/hooks</kbd>에서 설치한 훅을 확인하세요. [설치 및 활성화 안내](docs/installation.md)

<a name="어떤-모델이-호출되나"></a>

## 🔀 어떤 모델이 호출되나

```mermaid
flowchart TD
    H["Claude Code · Codex · agy"] -->|"프롬프트 제출"| L["로컬 라우터<br/>의도와 전송 범위 확인"]
    L -->|"판단 · 태깅"| D["Jev · Gemini · Wiz"]
    L -->|"도구 검색 · 후보 정렬"| S["OpenToolSearch<br/>Embed · Rerank"]
    D --> R["호스트가 원래 작업 계속"]
    S --> R
    L -.->|"키 누락"| R
    classDef host fill:#171E30,stroke:#C084FC,color:#F7F3FF;
    classDef local fill:#102729,stroke:#00F5D4,color:#E0FFFA;
    classDef decision fill:#2D2419,stroke:#FFBB54,color:#FFF1D4;
    classDef search fill:#112B39,stroke:#38BDF8,color:#E2F6FF;
    class H,R host;
    class L local;
    class D decision;
    class S search;
```

| 입력 예시 | 호출 모델 | 호스트에 돌아오는 결과 |
|---|---|---|
| “회의 공지문을 써 줘” | `typesafe/jev-latest` | 작성·코딩·일반 대화의 작업 유형. 공지문은 호스트가 작성합니다. |
| “내일 오전 회의 일정을 찾아 줘” | `bizrouter/opentoolsearch-embed-0.6b` | 카탈로그에서 찾은 도구 후보. 후보가 여럿이면 재정렬합니다. 캘린더 도구는 개인 카탈로그에 등록하세요. |
| “도구 후보 재정렬 calendar.list calendar.search” | `bizrouter/opentoolsearch-rerank-0.6b` | 등록된 두 후보를 요청과의 관련도 순으로 정렬한 목록. |
| “저비용 태깅 …” | `bizrouter/wiz` | 짧은 입력을 지정한 분류표의 태그로 분류합니다. `low_cost_tagging`을 켜면 분류·태깅 요청에서 자동으로 선택합니다. |
| “정밀 재평가 …” | `google/gemini-decision-1` | 명시적으로 요청한 문항의 판정. Jev의 판단 강도가 0.8 미만인 경우에도 같은 문항을 한 번 재평가합니다. |

<details open>
<summary><strong>두 경로의 동작 예시</strong></summary>

| 도구를 찾을 때 | 판정을 재검토할 때 |
|:---:|:---:|
| <picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/art/search.png"><img src="docs/art/search.gif" alt="검색 예시. 질의를 임베딩해 후보를 찾고, 후보가 둘 이상이면 재정렬합니다."></picture> | <img src="docs/art/review.svg" alt="Jev 판단 강도가 0.8 미만이면 Gemini에 같은 문항을 보냅니다. 0.8 이상이면 Jev 판정을 사용합니다."> |

시연용 예시입니다. 검색 후보는 최대 25개이며, 오른쪽 눈금은 재검토 기준을 나타냅니다.

</details>

<details>
<summary>Jev의 판단 강도는 어떻게 계산하나요?</summary>

예·아니오 판단(Noul)에서 $p$는 ‘예’의 확률입니다. 양쪽 답 중 어느 쪽에 더 무게가 실리는지 다음 식으로 계산합니다.

$$
s = \max(p, 1-p)
$$

선택(Choice)과 점수(Score)는 응답의 `confidence`를 사용합니다. $s < 0.8$일 때 Gemini로 재검토하며, 정확히 0.8이면 Jev 판정을 사용합니다.

</details>

> [!NOTE]
> 기본 카탈로그에는 `vault-recall`, `vault-ingest`, `vault-process-inbox`, `vault-trace`가 들어 있습니다. 개인 설정의 `catalog`를 지정하면 해당 목록을 사용합니다. 실제 도구의 설치 여부와 실행 권한은 호스트가 확인하며, 후보가 없어도 일반 판단 경로가 동작합니다.

<a name="어떤-데이터가-전송되나"></a>

## 🔐 어떤 데이터가 전송되나

모든 외부 요청의 수신지는 `api.bizrouter.ai`입니다. 기본 모드는 한국어·영어 프롬프트에서 `calendar or meetings`, `draft or rewrite`처럼 미리 정의된 **의도 표지**를 로컬에서 골라냅니다. 원문, 이름, 구체적인 날짜, 파일 본문, 대화 이력은 기본 판단 요청에 포함하지 않습니다. 이때 모델이 판단하는 대상은 작업 유형입니다.

| 기능 | BizRouter로 보내는 내용 |
|---|---|
| 도구 검색·재정렬 | 기본 질의는 의도 표지입니다. 아래 조건에 맞는 선택 구간이 있으면 그 원문을 질의로 보냅니다. 도구 이름·설명은 벡터를 만들거나 후보를 재정렬할 때 전송합니다. 도구 벡터는 내용 해시로 로컬에 캐시하고, 새 검색 질의는 매번 임베딩합니다. |
| 사용자 분류표 | `labels`의 이름·설명. 선택 구간 전송 설정과 별개로 분류 기준에 포함됩니다. |
| 선택 구간을 사용한 요청 | 개인 설정에서 `allow_selected_text`를 켠 뒤 해당 제출에서 `<route-input>공개 가능한 문장</route-input>`으로 지정한 구간 하나. 앞뒤 공백을 뺀 길이가 1~1,600자일 때만 사용합니다. |

> [!CAUTION]
> 선택 구간, 도구 설명, 분류표에는 외부 제공이 가능한 내용만 넣으세요. 선택 구간에서 이메일·토큰·연락처 등 알려진 민감 패턴을 감지하면 의도 표지로 돌아가지만, 패턴 검사로 모든 민감 정보를 찾을 수는 없습니다.

<a name="선택-설정"></a>

## ⚙️ 선택 설정

기본 파일은 사용자 홈의 `.agentic-vault-decision-router/config.json`입니다. 다른 파일을 사용하려면 `AVDR_CONFIG`에 절대 경로를 지정하세요. 기존 `v0.3.0` 이하 경로(`.agentic-vault-prompt-router/config.json`)와 환경변수(`AVPR_CONFIG`, `AVPR_STATE_DIR`)도 하위 호환 폴백으로 자동 인식합니다. 저장소를 열어도 그 안의 설정이나 스킬은 자동으로 전송되지 않습니다.

```json
{
  "allow_selected_text": false,
  "sanitize_selected_text": false,
  "low_cost_tagging": false,
  "hybrid_search": true,
  "rerank_min_score": null,
  "rerank_min_gap_ratio": null,
  "rerank_max_results": 5,
  "decision_cache_ttl": 0,
  "decision_cache_delta": 0.05,
  "circuit_failure_threshold": 0,
  "circuit_cooldown_seconds": 20,
  "circuit_allowed_fails": null,
  "fallback_models": null,
  "cost_prices": {},
  "bandit": {"enabled": false},
  "calibration": {
    "quality_dial": "balanced",
    "threshold": 0.8,
    "max_escalations": 1,
    "cost_budget": null,
    "escalation_thresholds": {}
  },
  "telemetry": false,
  "labels": {
    "shipping": "Delivery or shipping inquiry",
    "billing": "Payment or billing inquiry",
    "other": "Other inquiry or insufficient evidence"
  },
  "catalog": [
    {"name": "calendar.list", "description": "List events for a given date", "examples": ["내일 오전 회의 일정"]},
    {"name": "calendar.search", "description": "Search meetings by topic"}
  ]
}
```

위 설정에서 `allow_selected_text`를 `true`로 바꾸고 `저비용 태깅 <route-input>택배가 언제 도착하나요?</route-input>`를 제출하면 Wiz가 `shipping`, `billing`, `other` 중 하나를 반환합니다. `sanitize_selected_text`를 함께 켜면 이메일·전화번호·경로·주소·연락처 등 맥락 PII만 유형 태그(`<EMAIL>`, `<PHONE>`, `<PATH>`, `<URL>`, `<ADDRESS>`, `<CONTACT>`)로 치환하고, 암호화 비밀·Luhn 카드·주민번호·숨은 유니코드(`Cf`/`Cc`/BiDi/VS/Tag)는 여전히 원천 차단합니다. `calibration` 블록(`threshold`, `min_margin`, 모델별 단조 보정 프로파일)과 `rerank_min_score` 기권 컷오프, 유한 의도 표지 전용 검증 캐시(`decision_cache_ttl`), 실패 서킷브레이커(`circuit_failure_threshold`), 프롬프트 비포함 로컬 원격계측(`telemetry`)도 선택적으로 켤 수 있습니다. 선택 구간을 포함한 `예/아니오`는 Noul, `명확도 점수`는 0–2점 루브릭을 사용합니다.

v0.5.0의 라우팅 개선은 모두 선택 설정으로 켭니다. `calibration.quality_dial`은 `cost`·`balanced`·`quality` 중 하나로, 임계값과 에스컬레이션 횟수를 함께 움직입니다(기본값 `balanced`는 v0.4.0과 동일). `calibration.escalation_thresholds`는 모델별 임계값, `max_escalations`는 한 제출당 강한 모델 호출 상한, `cost_budget`은 에스컬레이션을 멈추는 누적 예상 지출 상한입니다. `fallback_models`는 일시적 실패 시 시도할 판단 모델 순서(기본값은 Jev→Gemini, Gemini→Jev), `circuit_allowed_fails`는 서킷이 열리기까지 허용하는 연속 실패 횟수입니다. `cost_prices`는 모델별 100만 토큰당 입·출력 단가(`{"input": …, "output": …}`)로, 원격계측의 `cost_usd`를 계산합니다. 라우터는 가격표를 내장하지 않으므로 설정하지 않으면 비용을 보고하지 않습니다. `bandit.enabled`를 `true`로 바꾸면 첫 판단 모델을 Thompson 샘플링 밴딧이 고르고, 캐스케이드 합의 여부를 보상 신호로 씁니다. 어느 설정도 기본 라우팅을 바꾸지 않습니다.

> [!TIP]
> 카탈로그가 크면 체크아웃한 저장소에서 `python -B -m decision_router.index`를 실행해 벡터를 미리 준비하세요. 바뀐 정의만 전송합니다. 사전 준비를 생략하면 첫 검색에 이 작업의 비용과 지연이 포함됩니다.

> [!WARNING]
> 플러그인을 활성화하면 새 제출마다 외부 요청을 시도해 과금될 수 있습니다. 검색 뒤 재정렬이나 Jev 뒤 재평가가 이어지면 한 제출에서 모델을 여러 번 호출합니다.

한 제출에서 모델을 호출할 수 있는 시간은 총 **6초**입니다. 2단계 재정렬만 실패하면 1단계 후보를 사용합니다. 키가 비었으면 네트워크 전송 전에, 인증 거절·시간 초과·응답 형식 오류가 있으면 해당 단계에서 알리고 원래 작업을 계속합니다. [중복 제출 처리와 호스트별 실패 표시](docs/installation.md#제출과-오류-처리)

<a name="검증"></a>

## 🧪 검증

```sh
python -B -m unittest discover -s tests -v
python -B -m decision_router.evaluate
```

오프라인 테스트와 평가 하네스는 공급자 요청·응답 형식, 외부 전송 범위·숨은 유니코드 차단, 부정어 처리, 하이브리드 BM25+RRF·리랭커 기권, 등단조 보정(ECE)·표면 난이도 대조군, 검증 캐시·서킷브레이커, 호스트 이벤트와 패키지 선언을 검사합니다. [GitHub Actions 실행 기록](https://github.com/Technoetic/agentic-vault-decision-router/actions/workflows/test.yml) · [v0.5.0 릴리스 노트](docs/releases/v0.5.0.md) · [참고 문헌](docs/references.md)

<details>
<summary><strong>라우터 소스와 파일별 역할</strong></summary>

<!-- md-viz:start:repo-tree -->
```text
decision_router/    ← 라우터 패키지 (Python 3.10+ 표준 라이브러리 전용)
├── __init__.py     ← 파이썬 패키지 선언
├── cache.py        ← 검증형 결정 캐시, 서킷브레이커, 비민감 원격계측
├── calibration.py  ← 마진·엔트로피, PAVA 등단조 보정, 캐스케이드 합의 중재
├── catalog.py      ← 도구 카탈로그, TDWA·BM25+RRF 검색, float32 BLOB 캐시, 리랭커 기권
├── evaluate.py     ← 오프라인 라우팅·보안·보정 평가 하네스 (eval/dataset.json)
├── host.py         ← 호스트 이벤트와 중복 제출 처리
├── index.py        ← 도구 벡터 사전 생성 명령
├── inputs.py       ← NFKC/UTS #39 정규화, 부정어 가드, 3단 최소화·의도 표지 추출
├── providers.py    ← BizRouter Keep-Alive 요청, 점수 보존 리랭크, 응답 검증
└── router.py       ← 모델 선택, 보정 기반 재평가, 합의 표기
```
<!-- md-viz:end:repo-tree -->

</details>

**공급자 문서**　[검색·재정렬 API](https://bizrouter.ai/docs/embeddings) · [판단 API](https://bizrouter.ai/docs/decisions) · [Jev 모델 지정](https://bizrouter.ai/docs/systemone)
