#!/usr/bin/env bash
# Invoke once for a work item. Multiple roots support a batch spanning projects.
set -euo pipefail
if [ "$#" -eq 0 ]; then
  set -- "$(cd "$(dirname "$0")/.." && pwd)"
fi
work="$(mktemp -d)"
trap 'rm -f "$work/prompt"; rmdir "$work"' EXIT
"${PYTHON:-python3}" - "$@" > "$work/prompt" <<'PY'
from pathlib import Path
import sys

print("""독립 코드 리뷰어로 아래 프로젝트를 검토해 주세요. 각 프로젝트 README에 기록된
과제 범위와 검증 결과를 기준으로 실질적인 오류를 우선합니다. 도구나 다른 에이전트를
호출하지 말고, 한국어로 프로젝트명/파일/위치/심각도/근거/수정 제안을 구분해 주세요.
특히 CV의 꼭짓점 및 ID 평가, NLP 어휘 누수와 정규화, 금융 Train-only 전처리와
5-1 모델 재사용, NumPy VJP 및 GRU 날짜 누수를 확인합니다. 공개 데이터와 모델
파일은 리뷰 입력에서 제외됩니다. 목록과 참조 경로는 확인할 수 있습니다.""")
for argument in sys.argv[1:]:
    root = Path(argument).resolve()
    print(f'\n== {root.name} ==')
    candidates = [root/'README.md', root/'requirements.txt', root/'AGENTS.md', root/'.gitignore']
    for folder in ('src', 'scripts', 'doc', 'tests'):
        candidates.extend(sorted((root/folder).glob('*.py')))
        candidates.extend(sorted((root/folder).glob('*.md')))
    for path in candidates:
        if path.is_file():
            print(f'\n--- {path.relative_to(root)} ---\n{path.read_text(encoding="utf-8")}')
    print('산출물 경로:')
    for folder in ('data', 'outputs'):
        for path in sorted((root/folder).glob('*')):
            if path.is_file():
                print(path.relative_to(root))
PY
claude -p --tools "" --strict-mcp-config --setting-sources "" \
  --disable-slash-commands --no-session-persistence < "$work/prompt"
