# Соглашения о коммитах

Правило проекта: **все сообщения коммитов — на английском языке и в формате
[Conventional Commits](https://www.conventionalcommits.org/ru/v1.0.0/)**.

## Формат

```text
<type>(<scope>): <description>

[optional body]

[optional footer(s)]
```

- `type` — обязателен, из списка ниже;
- `scope` — необязателен: модуль или область (`data`, `trainer`, `docs`,
  `registry`, `notebooks`, `config`);
- `description` — короткое описание в повелительном наклонении, со строчной
  буквы, без точки в конце, до 72 символов;
- `body` — зачем изменение, а не что (что видно в diff);
- `footer` — `BREAKING CHANGE: ...` или ссылки на issues.

## Типы

| Тип | Когда использовать |
|---|---|
| `feat` | новая функциональность |
| `fix` | исправление ошибки |
| `docs` | только документация и комментарии |
| `refactor` | изменение кода без изменения поведения |
| `perf` | улучшение производительности |
| `test` | тесты |
| `build` | сборка, зависимости, `pyproject.toml` |
| `ci` | CI/CD и хуки |
| `chore` | рутина, не влияющая на код и тесты |
| `style` | форматирование без изменения логики |
| `revert` | откат предыдущего коммита |

## Примеры

```text
feat(trainer): add grouped OOF ensemble selection
fix(data): deduplicate text_clean across the whole corpus
docs(model-card): document residual near-duplicates
refactor(pipeline): fit threshold on grouped validation only
test(datasets): cover grouped split without leakage
chore(config): move model_selection.json to configs/
```

## Запрещено

- сообщения на русском или другом языке;
- `update`, `fix`, `changes`, `wip` без типа;
- описание с заглавной буквы и с точкой в конце;
- несколько несвязанных изменений в одном коммите — их лучше разделить.
