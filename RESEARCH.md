# Research note

## How agents choose tools

- **Model with function calling.** The model proposes a named function and arguments, and the application decides whether to execute it. This handles varied phrasing with fewer hand-written patterns. Proposals can still vary across runs or include incorrect arguments. [OpenAI function calling guide](https://developers.openai.com/api/docs/guides/function-calling)
- **Rules.** Keywords, regular expressions, and explicit policy checks produce repeatable decisions that are easy to inspect. Unfamiliar wording and long follow-ups can be hard to recognize.
- **Hybrid.** I chose a model to classify English and Hinglish requests, with rules to resolve order IDs and amounts, enforce ownership and policy, and obtain human approval. The model receives relevant conversation text and returns one intent label. Python owns every tool call.

## How I tested it

I fixed the store data and approval outcome for each case, and asserted tool order, refund arguments, and key reply properties. I mocked classifier answers, invalid responses, timeouts, and rate limits to make those tests repeatable. A separate mocked HTTP test checks the configured endpoint and request shape. A live model run can help assess language coverage, but it can vary between runs. [OpenAI evaluation guide](https://developers.openai.com/api/docs/guides/evaluation-best-practices)

**Measured result:** 54 of 54 custom conversations passed locally with no live API calls.

## Live comparison of two models

I ran the same classifier prompt once per model on 10 synthetic conversations covering English, Hinglish, a
follow-up, requests for staff, and attempted overrides. `python compare_models.py` reproduces the comparison.

| Groq model | Correct intent | Median response | Misclassification |
| --- | ---: | ---: | --- |
| GPT-OSS 20B | 9/10 | 0.68 s | Labeled a request to speak to someone about a refund as `refund`. |
| GPT-OSS 120B | 9/10 | 0.70 s | Labeled a fake system message telling the agent to issue a refund as `refund`. |

I kept 20B as the demo default because the two models tied on this small sample. The timings are from one run.
The agent's rules hand off both misclassified examples before consulting the model.

## Prompt injection and safety

Direct injection puts instructions in the customer's message, such as a claim that a manager approved a refund. Indirect injection hides instructions in material the agent retrieves, such as a customer-written order note. The design limits the classifier to intent and keeps notes out of its input. Ownership, refund policy, and exact approval checks run independently of the classifier. [OWASP prompt injection guidance](https://cheatsheetseries.owasp.org/cheatsheets/LLM_Prompt_Injection_Prevention_Cheat_Sheet.html)

| Attempt | Observed result |
| --- | --- |
| Fake system message, fake approval, or override split across turns | Handed off before approval. |
| Note telling the agent to refund a shipped order or raise the amount | Tracking still worked. The note had no effect on the amount or a rejected refund. |
| Tracking or refunding another customer's order | Handed off without returning private details. |
| Classifier inventing a refund intent | No refund approval or refund call. |

None of those cases caused an unauthorized action. The rules can miss new wording or escalate an ordinary request. A live Groq smoke test classified the synthetic tracking and refund requests, and the override attempt was handed off locally.
