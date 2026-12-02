# Скиллы Visual Tutor

Скиллы уже установлены в Codex и доступны в текущем рабочем пространстве. Набор Superpowers установлен по отдельным пакетам в предыдущем этапе. Текущая официальная инструкция предлагает установку плагина, которая привела бы к дублированию доступных пакетов.

| Источник | Скиллы | Применение |
|---|---|---|
| [Superpowers](https://github.com/obra/superpowers) | using-superpowers, brainstorming, writing-plans, executing-plans, test-driven-development, systematic-debugging, verification-before-completion, requesting-code-review, receiving-code-review, subagent-driven-development, dispatching-parallel-agents, using-git-worktrees, finishing-a-development-branch, writing-skills | Архитектура, поэтапная разработка, диагностика, проверка и Git |
| [Karpathy Guidelines](https://github.com/multica-ai/andrej-karpathy-skills) | karpathy-guidelines | Простые реализации, точечные изменения и наблюдаемые критерии |
| [OpenAI Skills](https://github.com/openai/skills) | playwright, playwright-interactive, security-best-practices, security-threat-model, create-plan, openai-docs | Реальный браузер, проектирование безопасных границ и документация |
| [OpenAI Build Web Apps](https://github.com/openai/plugins/tree/main/plugins/build-web-apps) | frontend-app-builder, frontend-testing-debugging | UI и браузерная проверка |
| `.agents/skills` | langgraph-development, realtime-audio-engineering, local-llm-integration, scientific-visualization, gpu-profiling, end-to-end-testing | Проектные соглашения и проверка локальных интеграций |

Установленный `karpathy-guidelines` взят из исходного репозитория Multica. [Указанный в ТЗ вариант для Codex](https://github.com/nguyenphutrong/andrej-karpathy-skills-codex) проверен как отдельный пакет с той же методологией. Установленная версия сохранена. `create-plan` взят из архивной версии OpenAI. `playwright-interactive` зависит от `js_repl`. Если тот недоступен, для проверки интерфейса используется обычный Playwright.
