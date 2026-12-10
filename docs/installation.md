# 설치와 첫 제출

이미 Agentic Vault를 쓰는 호스트에 이 저장소를 추가로 설치합니다. 호스트가 실행되는 환경에서 `python --version`이 3.10 이상이어야 합니다. 패키지를 설치할 때 별도로 받을 Python 라이브러리는 없습니다. macOS·Linux에서 `python3`만 제공하는 경우 `python3 -m venv .venv`로 가상 환경을 만들고 `source .venv/bin/activate`를 실행한 터미널에서 호스트를 시작할 수 있습니다.

활성화하면 일반 프롬프트를 제출할 때마다 해당 경로의 외부 모델에 요청을 시도합니다. 기본 입력은 로컬에서 추출한 의도 표지입니다. 보낼 데이터와 요금 범위를 확인한 뒤 호스트 프로세스 환경에 `TYPESAFE_API_KEY`와 사용할 경로의 `BIZROUTER_API_KEY`를 설정하세요. 환경을 바꿨으면 호스트를 다시 시작하세요. [모델 선택 및 전송 범위](../README.md)

## Claude Code

```sh
claude plugin marketplace add Technoetic/agentic-vault-prompt-router
claude plugin install agentic-vault-prompt-router@agentic-vault-prompt-router
claude plugin details agentic-vault-prompt-router@agentic-vault-prompt-router
```

마지막 명령의 `Hooks (1)`에 `UserPromptSubmit`이 보이면 새 세션을 열고 “회의 공지문을 써 줘”처럼 일반 문장을 제출하세요. 로컬 체크아웃을 쓰려면 첫 명령의 GitHub 저장소 이름을 체크아웃의 절대 경로로 바꾸세요. 제거하려면 `claude plugin uninstall agentic-vault-prompt-router@agentic-vault-prompt-router`를 실행합니다. [Claude Code 훅](https://code.claude.com/docs/en/hooks#userpromptsubmit)

## Codex CLI

```sh
codex plugin marketplace add Technoetic/agentic-vault-prompt-router
codex plugin add agentic-vault-prompt-router@agentic-vault-prompt-router
codex plugin list --marketplace agentic-vault-prompt-router --json
```

목록에서 `installed`와 `enabled`가 모두 `true`인지 확인하세요. 신뢰하는 작업 공간에서 새 세션을 시작하고 `/hooks`를 열어 이 플러그인의 `UserPromptSubmit` 명령을 검토하고 신뢰하세요. 명령은 설치 폴더의 `hook.py`를 `codex` 인자로 실행합니다. 플러그인 갱신 후 재검토를 요구하면 변경된 정의와 스크립트를 확인하세요. 로컬 체크아웃 설치는 첫 명령에 체크아웃의 절대 경로를 지정합니다. 제거 명령은 `codex plugin remove agentic-vault-prompt-router@agentic-vault-prompt-router`입니다. [Codex 훅](https://developers.openai.com/codex/hooks/)

## Antigravity CLI

```sh
agy plugin install https://github.com/Technoetic/agentic-vault-prompt-router
agy plugin list --json
```

목록에서 `name`이 `agentic-vault-prompt-router`, `source`가 `antigravity`, `enabled`가 `true`이고 `hooks`에 같은 이름이 있는지 확인하세요. 새 세션의 `/hooks`에서 `PreInvocation`과 `Stop`을 확인합니다. 로컬 체크아웃에서도 설치할 수 있습니다.

```sh
agy plugin validate --strict .
agy plugin install .
```

Antigravity는 설치 폴더를 기준으로 `./hook.py`를 실행합니다. 매 모델 호출 전에 `PreInvocation`이 발생합니다. 라우터는 첫 호출(`invocationNum=0`)에서 대화 식별자와 시작 단계 수의 조합을 예약하고, 도구 실행 뒤의 후속 호출은 건너뜁니다. 완전히 유휴 상태인 `Stop`을 받으면 턴을 닫습니다. 이 이벤트를 놓쳐도 새 첫 호출의 단계 수가 증가하면 다시 처리합니다. Antigravity에는 전용 제출 ID가 없어 압축 뒤 시작 단계 수가 이전 값과 겹치거나 다른 훅이 실행을 강제로 이어 가면 턴 판별이 달라질 수 있습니다. 제거 명령은 `agy plugin uninstall agentic-vault-prompt-router`입니다. [Antigravity 플러그인 구성](https://antigravity.google/docs/build-plugins/) · [Antigravity 훅](https://antigravity.google/docs/hooks/)

## 실행 확인

실제 TypeSafe API를 연결한 Windows 설치 시험에서 Claude Code에 가상 동아리 공지문 작성을, Codex에 정수 덧셈 함수 구현을 요청했습니다. 두 호스트의 설치된 훅은 기본 의도 표지를 Jev로 보냈고, 각각 `jev-1.14.0 | task: write`와 `jev-1.14.0 | task: code`를 호스트에 전달했습니다. 로컬 모의 모델이 이 문맥을 받은 후 두 CLI 턴 모두 정상 종료했습니다. 다른 Codex 시험에서 ‘write’와 ‘code’가 함께 포함된 문장은 `clarify`였고, 재평가 키가 없을 때도 첫 판정이 전달됐습니다.

Claude Code는 `prompt_id`, Codex는 `turn_id`를 세션 식별자와 함께 사용합니다. 같은 문장을 다시 제출하면 별도의 제출로 처리합니다. `prompt_id`가 없는 이전 Claude Code에서는 각 제출 훅을 개별 처리하므로 훅 재전달 시 요청이 반복될 수 있습니다. 실패하면 두 호스트에 한 줄 상태와 모델용 문맥을 반환합니다. Antigravity는 원래 작업을 계속하고 실패를 사용자에게 알려 달라는 시스템 메시지를 턴에 추가합니다.

Windows에서 Claude Code 2.1.330, Codex CLI 0.150.1, Antigravity CLI 1.5.27의 로컬 설치와 훅 발견을 임시 프로필로 확인했습니다. Claude Code와 Codex의 실제 CLI 세션에서 같은 예제 문장을 두 번 제출했고, API 키 누락 상태가 로컬 모의 모델에 전달된 뒤 두 턴 모두 완료됐습니다.

Antigravity CLI에서는 같은 문장을 한 대화에 두 번 제출했습니다. 두 제출의 첫 호출은 각각 단계 1과 4에서 시작했고, 두 응답 모두 원래 요청을 마치고 키 누락을 알렸습니다. 도구로 가상 파일을 읽는 별도 턴에서는 첫 모델 호출에만 라우팅 메시지 한 건이 추가됐고, 두 번째 호출과 종료 훅은 메시지 0건을 반환했습니다. TypeSafe 키를 연결해 가상의 소풍 초대문을 요청한 시험에서는 훅이 `jev-1.14.0`의 작업 유형을 전달했고, Antigravity가 초대문을 반환해 종료 코드 0을 기록했습니다. 세 시험 모두 임시 홈과 작업 공간에서 공식 CLI의 헤드리스 모드로 진행했습니다. [Antigravity CLI 사용 범위](https://antigravity.google/docs/faq)
