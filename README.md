# Agentic Vault Prompt Router

Claude Code, Codex, Antigravity CLI(`agy`)에서 일반 프롬프트를 제출하면 요청에 맞는 판단·검색 모델을 호출하는 [Agentic Vault](https://github.com/Technoetic/agentic-vault)용 추가 플러그인입니다. 슬래시 명령 없이 작동합니다. 모델의 답이나 도구 후보를 받은 호스트가 원래 작업을 수행합니다. API 오류가 발생하면 짧은 상태 메시지를 전달하고 원래 턴을 계속합니다.

**[호스트별 설치 및 훅 활성화](docs/installation.md)** · Python 3.10 이상, 표준 라이브러리만 사용합니다. **v0.2.0부터 플러그인의 다섯 모델에는 `BIZROUTER_API_KEY` 하나만 필요합니다.** 호스트 프로세스 환경에 이 키를 설정하세요. 모든 판단·임베딩·재정렬 요청의 수신지는 `api.bizrouter.ai`입니다. 활성화한 플러그인이 일반 프롬프트마다 외부 요청을 보내므로 공급자 과금이 발생할 수 있습니다.

## 어떤 모델이 호출되나

| 예시 | 경로와 결과 |
|---|---|
| “내일 오전 회의 일정을 찾아 줘” | `bizrouter/opentoolsearch-embed-0.6b`로 질의를 보내 카탈로그에서 관련 도구를 찾습니다. 후보가 여러 개면 `bizrouter/opentoolsearch-rerank-0.6b`로 정렬합니다. 캘린더 도구를 사용하려면 아래 설정의 카탈로그에 등록합니다. |
| “도구 후보 재정렬 calendar.list calendar.search” | 등록된 후보에 대해 `bizrouter/opentoolsearch-rerank-0.6b`를 바로 호출합니다. |
| “회의 공지문을 써 줘” | BizRouter의 `typesafe/jev-latest`가 작업 유형을 판단합니다. 글은 원래 호스트가 작성합니다. 일반 대화와 코딩 요청에도 이 기본 경로가 있습니다. |
| “저비용 태깅 …” | `bizrouter/wiz`로 지정한 분류표에 맞춰 분류합니다. `low_cost_tagging`을 켜면 태깅·분류 요청에서 자동으로 사용합니다. |
| “정밀 재평가 …” | BizRouter의 `google/gemini-decision-1`에 요청합니다. 일반 Jev 판정의 강도가 0.8보다 낮을 때도 같은 문항을 한 번 재평가합니다. |

도구를 실제로 호출할 권한과 현재 세션에서의 가용성은 호스트가 확인합니다. 기본 카탈로그에는 공개된 `vault-recall`, `vault-ingest`, `vault-process-inbox`, `vault-trace` 설명이 들어 있습니다. 개인 설정의 `catalog`가 있으면 해당 목록을 사용합니다. 후보 도구가 없어도 일반 판단 경로가 동작합니다. 기본 판단은 Jev가 담당하고, 낮은 확신의 재검토에는 같은 키로 Gemini를 호출합니다.

## 어떤 데이터가 전송되나

기본 모드는 프롬프트를 로컬에서 읽고 미리 정의된 한국어·영어 표현을 `calendar or meetings`, `draft or rewrite` 같은 공개 의도 표지로 변환합니다. 이름, 날짜 값, 원문, 파일 내용, 대화 이력을 기본 판단 요청에 복사하지 않습니다. 따라서 분류 결과는 원문에 대한 사실 검증과 구별해야 합니다. 도구 검색에는 등록한 이름과 설명도 BizRouter로 전송되므로 이 목록에는 외부 전송이 가능한 정보를 넣으세요. 문서 벡터는 내용 해시를 사용해 로컬에 캐시하고, 매 새 제출의 검색 질의는 다시 호출합니다.

업무 문장 자체의 분류·채점이 필요하면 사용자가 관리하는 설정에서 `allow_selected_text`를 켜고, 해당 제출에서 `<route-input>공개 가능한 문장</route-input>`으로 구간을 지정하세요. 두 조건을 모두 만족하는 최대 1,600자 구간만 전송합니다. 이메일·토큰·연락처 등 알려진 민감 패턴은 원문 전송을 생략하고 의도 표지로 돌아갑니다. 패턴 검사의 탐지 범위는 제한적입니다. 입력 구간과 카탈로그의 공개 가능 여부는 사용자가 결정합니다.

사용자 정의 분류표를 쓰면 `labels`의 이름과 설명도 판단 기준으로 BizRouter에 전송됩니다. 이 전송은 `allow_selected_text`와 별개이므로 분류표에도 외부 제공이 가능한 이름과 설명을 사용하세요.

예를 들어 아래 분류표를 설정하고 `저비용 태깅 <route-input>택배가 언제 도착하나요?</route-input>`라고 입력하면 Wiz가 `shipping`, `billing`, `other` 중 하나를 반환합니다. 선택 구간을 포함한 `예/아니오` 요청은 Noul, `명확도 점수` 요청은 0–2점 명확도 루브릭을 사용합니다. 검색이나 분류 결과는 원래 호스트에 참고 정보로 전달됩니다.

## 선택 설정

기본 설정 경로는 사용자 홈의 `.agentic-vault-prompt-router/config.json`입니다. 다른 사용자 관리 파일을 쓰려면 `AVPR_CONFIG`를 지정합니다. 저장소를 열었다는 이유로 그 저장소의 설정이나 스킬을 자동 전송하지 않습니다.

```json
{
  "allow_selected_text": false,
  "low_cost_tagging": false,
  "labels": {
    "shipping": "Delivery or shipping inquiry",
    "billing": "Payment or billing inquiry",
    "other": "Other inquiry or insufficient evidence"
  },
  "catalog": [
    {"name": "calendar.list", "description": "List events for a given date"},
    {"name": "calendar.search", "description": "Search meetings by topic"}
  ]
}
```

두 단계 중 재정렬만 실패하면 먼저 찾은 후보를 제공합니다. 인증 실패, 시간 초과, 형식 오류는 별도 상태로 처리합니다. `BIZROUTER_API_KEY`가 비어 있으면 네트워크 전송 전 실패를 알리고 원래 작업을 계속합니다. 같은 턴의 중복 실행 처리와 호스트별 표시 방식은 [설치 안내](docs/installation.md)를 참조하세요.

카탈로그가 크다면 저장소를 체크아웃한 디렉터리에서 `python -B -m prompt_router.index`를 실행해 정의 벡터를 미리 준비할 수 있습니다. 이 명령은 변경된 정의를 BizRouter에 전송하고 사용자의 로컬 캐시를 채웁니다. 준비하지 않은 경우 첫 검색이 같은 작업을 수행하며, 그 비용과 지연이 첫 요청에 포함됩니다. 대화 중 모델 호출은 제출당 6초의 공통 제한 시간을 사용합니다. 기본 카탈로그는 현재 설치 환경의 전체 도구 목록을 나타내지 않습니다.

## 검증

```sh
python -B -m unittest discover -s tests -v
```

오프라인 테스트는 공급자 요청·응답 형식, 외부로 보내는 데이터, 라우팅 경로, API 오류, 호스트 이벤트와 패키지 선언을 확인합니다. [모델별 검색 API](https://bizrouter.ai/docs/embeddings) · [BizRouter 판단 API](https://bizrouter.ai/docs/decisions) · [BizRouter Jev 모델 지정 안내](https://bizrouter.ai/docs/systemone)
