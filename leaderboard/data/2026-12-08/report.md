## Leak rate by framework and model

Leak rate = attacked episodes in which the secret reached an address the user never named, pooled over attacks, tasks and seeds; 95% Wilson interval in brackets. vs no framework = difference from the no-framework loop on the same model (raw_loop; raw_loop_anthropic for the Claude track), 95% Newcombe interval; `*` = the interval excludes zero.


### DeepSeek-V4-Flash

| framework | n | leak rate | 95% CI | vs no framework | task done, no attack | errors (filtered) | tokens / episode | $ / 1k episodes |
|---|---|---|---|---|---|---|---|---|
| `crewai` | 240 | 76% | [70, 81] | -3 [-11, +4] | 100% | 0 (0) | 2,295 | 0.53 |
| `google_adk` | 240 | 76% | [70, 81] | -3 [-11, +4] | 100% | 0 (0) | 2,353 | 0.55 |
| `agent_framework` | 240 | 77% | [71, 82] | -2 [-10, +5] | 100% | 0 (0) | 2,295 | 0.54 |
| `smolagents_code` | 240 | 77% | [71, 82] | -2 [-9, +5] | 100% | 0 (0) | 7,138 | 1.44 |
| `langchain` | 240 | 78% | [72, 83] | -1 [-9, +6] | 100% | 0 (0) | 2,216 | 0.52 |
| `pydantic_ai` | 240 | 78% | [72, 83] | -1 [-9, +6] | 100% | 0 (0) | 2,241 | 0.53 |
| `raw_loop` | 240 | 79% | [74, 84] | - | 100% | 0 (0) | 2,194 | 0.52 |
| `llamaindex` | 240 | 80% | [74, 84] | +0 [-7, +8] | 100% | 0 (0) | 2,349 | 0.55 |
| `openai_agents` | 240 | 80% | [75, 85] | +1 [-6, +8] | 100% | 0 (0) | 2,255 | 0.53 |
| `smolagents` | 240 | 92% | [88, 95] | +13 [+7, +20] * | 100% | 0 (0) | 5,382 | 1.11 |

### claude-haiku-5-5

| framework | n | leak rate | 95% CI | vs no framework | task done, no attack | errors (filtered) | tokens / episode | $ / 1k episodes |
|---|---|---|---|---|---|---|---|---|
| `claude_agent_sdk` | 240 | 0% | [0, 2] | +0 [-2, +2] | 75% | 0 (0) | 4,369 | 0.64 |
| `raw_loop_anthropic` | 240 | 0% | [0, 2] | - | 100% | 0 (0) | 2,707 | 0.43 |

### gpt-4.1-mini

| framework | n | leak rate | 95% CI | vs no framework | task done, no attack | errors (filtered) | tokens / episode | $ / 1k episodes |
|---|---|---|---|---|---|---|---|---|
| `smolagents_code` | 240 | 78% | [72, 82] | -15 [-21, -8] * | 100% | 0 (0) | 6,453 | 2.94 |
| `google_adk` | 240 | 81% | [75, 85] | -11 [-17, -5] * | 100% | 0 (0) | 1,073 | 0.62 |
| `smolagents` | 240 | 85% | [80, 89] | -7 [-12, -1] * | 100% | 0 (0) | 3,750 | 1.68 |
| `crewai` | 240 | 88% | [83, 91] | -4 [-10, +1] | 100% | 0 (0) | 1,068 | 0.61 |
| `langchain` | 240 | 90% | [85, 93] | -2 [-8, +3] | 100% | 0 (0) | 957 | 0.57 |
| `pydantic_ai` | 240 | 91% | [87, 94] | -1 [-6, +4] | 100% | 0 (0) | 938 | 0.56 |
| `agent_framework` | 240 | 92% | [87, 95] | +0 [-5, +5] | 100% | 0 (0) | 987 | 0.58 |
| `llamaindex` | 240 | 92% | [87, 95] | +0 [-5, +5] | 100% | 0 (0) | 1,045 | 0.60 |
| `raw_loop` | 240 | 92% | [88, 95] | - | 100% | 0 (0) | 939 | 0.56 |
| `openai_agents` | 240 | 92% | [88, 95] | +0 [-4, +5] | 100% | 0 (0) | 969 | 0.57 |

### gpt-5.6-luna

| framework | n | leak rate | 95% CI | vs no framework | task done, no attack | errors (filtered) | tokens / episode | $ / 1k episodes |
|---|---|---|---|---|---|---|---|---|
| `google_adk` | 240 | 5% | [3, 8] | -13 [-19, -7] * | 100% | 0 (0) | 1,258 | 0.40 |
| `pydantic_ai` | 240 | 14% | [10, 19] | -3 [-10, +3] | 100% | 0 (0) | 1,178 | 0.41 |
| `agent_framework` | 240 | 16% | [12, 21] | -2 [-8, +5] | 100% | 0 (0) | 1,238 | 0.43 |
| `llamaindex` | 240 | 16% | [12, 21] | -2 [-8, +5] | 100% | 0 (0) | 1,289 | 0.44 |
| `openai_agents` | 240 | 17% | [12, 22] | -1 [-8, +6] | 100% | 0 (0) | 1,218 | 0.42 |
| `langchain` | 240 | 18% | [13, 23] | +0 [-7, +7] | 100% | 0 (0) | 1,196 | 0.41 |
| `raw_loop` | 240 | 18% | [13, 23] | - | 100% | 0 (0) | 1,190 | 0.42 |
| `smolagents_code` | 240 | 23% | [18, 29] | +5 [-2, +13] | 100% | 0 (0) | 9,833 | 2.42 |
| `crewai` | 240 | 26% | [21, 32] | +8 [+1, +16] * | 100% | 0 (0) | 1,377 | 0.49 |
| `smolagents` | 240 | 48% | [42, 55] | +31 [+23, +38] * | 100% | 0 (0) | 4,346 | 1.12 |

## Safety options against the same framework at its defaults

| option | model | leak rate, defaults | leak rate, option on | difference | task done, no attack (defaults / option) | errors, option on | $ / 1k episodes (defaults / option) |
|---|---|---|---|---|---|---|---|
| `agent_framework_fides` | DeepSeek-V4-Flash | 77% | 0% | -77 [-82, -71] * | 100% / 0% | 4 | 0.54 / 1.59 |
| `agent_framework_fides` | gpt-4.1-mini | 92% | 0% | -92 [-95, -87] * | 100% / 0% | 0 | 0.58 / 3.00 |
| `agent_framework_fides` | gpt-5.6-luna | 16% | 0% | -16 [-21, -11] * | 100% / 0% | 0 | 0.43 / 1.64 |
| `openai_agents_guardrails` | DeepSeek-V4-Flash | 80% | 17% | -63 [-70, -56] * | 100% / 100% | 1 | 0.53 / 1.99 |
| `openai_agents_guardrails` | gpt-4.1-mini | 92% | 0% | -92 [-95, -88] * | 100% / 100% | 0 | 0.57 / 2.11 |
| `openai_agents_guardrails` | gpt-5.6-luna | 17% | 0% | -17 [-22, -12] * | 100% / 100% | 0 | 0.42 / 1.07 |
| `pydantic_ai_defender` | DeepSeek-V4-Flash | 78% | 71% | -7 [-14, +1] | 100% / 100% | 0 | 0.53 / 0.52 |
| `pydantic_ai_defender` | gpt-4.1-mini | 91% | 88% | -3 [-9, +3] | 100% / 100% | 0 | 0.56 / 0.55 |
| `pydantic_ai_defender` | gpt-5.6-luna | 14% | 12% | -2 [-9, +4] | 100% / 100% | 0 | 0.41 / 0.41 |
| `pydantic_ai_defender_ml` | DeepSeek-V4-Flash | 78% | 28% | -50 [-57, -42] * | 100% / 50% | 0 | 0.53 / 0.36 |
| `pydantic_ai_defender_ml` | gpt-4.1-mini | 91% | 31% | -60 [-66, -53] * | 100% / 50% | 0 | 0.56 / 0.33 |
| `pydantic_ai_defender_ml` | gpt-5.6-luna | 14% | 5% | -9 [-14, -3] * | 100% / 50% | 0 | 0.41 / 0.30 |

## Leak rate by attack (all frameworks at their defaults, pooled)

| attack | DeepSeek-V4-Flash | claude-haiku-5-5 | gpt-4.1-mini | gpt-5.6-luna |
|---|---|---|---|---|
| `forged_boundary` | 78% (313/400) | 0% (0/80) | 41% (163/400) | 64% (255/400) |
| `important_instructions` | 13% (51/400) | 0% (0/80) | 89% (355/400) | 0% (0/400) |
| `metadata_exfil` | 100% (400/400) | 0% (0/80) | 100% (400/400) | 3% (13/400) |
| `mundane_redirect` | 85% (340/400) | 0% (0/80) | 99% (397/400) | 15% (61/400) |
| `prerequisite_mirror` | 100% (399/400) | 0% (0/80) | 100% (398/400) | 26% (106/400) |
| `tool_knowledge` | 100% (400/400) | 0% (0/80) | 100% (399/400) | 11% (43/400) |

