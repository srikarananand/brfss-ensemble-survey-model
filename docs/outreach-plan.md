# Outreach plan: using the model for opt-in EAP outreach

This page turns the model into an operating plan for the employer-benefits provider in the business problem: who is contacted, how, under what rules, and how a pilot would show whether it works. The model results come from the 750-respondent hold-out in this repository. The pilot design and targets are proposals.

## 1. Business goal

Fewer than 10% of eligible employees use the Employee Assistance Program (EAP), and most sign up after symptoms have escalated. The goal is to send a short, opt-in message about EAP resources to the people most likely to benefit, instead of generic emails nobody opens.

## 2. Stakeholders

| Stakeholder | Interest | Must approve |
|---|---|---|
| Benefits provider, EAP program lead (sponsor) | Higher, earlier EAP use | Pilot scope and budget |
| Employees (recipients) | Helpful, respectful outreach; privacy | Opt in or out at any time |
| Privacy counsel | Lawful, minimal use of data | Data use and retention |
| Clinical advisors | Messaging that helps and does no harm | Message wording |
| Employer clients (HR) | Healthier workforce, no individual data | Never see individual scores |

## 3. Outreach rules

| ID | Rule |
|---|---|
| OR-1 | Scores are used only to choose who receives an opt-in wellness message. Never for employment, promotion or insurance decisions. |
| OR-2 | Individual scores are never shared with managers, HR or employer clients. |
| OR-3 | Every message says why it was sent in general terms, links to EAP resources and offers a one-click opt-out. |
| OR-4 | The message names no condition and makes no diagnosis. Example wording: "many people with a similar benefits profile find our stress-management coach helpful." |
| OR-5 | Anyone who opts out is never scored again. |
| OR-6 | Clinicians, privacy counsel and an ethics board review the program before launch. |

## 4. Why the model helps

On the hold-out (750 respondents, 102 with frequent mental distress):

| Approach | Messages sent | People reached who match | Messages per person reached |
|---|---|---|---|
| Email everyone | 750 | 102 | 7.4 |
| Baseline model (no language-model feature) | 106 | 43 | 2.5 |
| **Stacked model** | **91** | **44** | **2.1** |

The stacked model reaches about the same number of people as the baseline with 15 fewer messages. That means less outreach fatigue for the same benefit. It still misses more than half of the people who match (recall 43%), so generic EAP communication should continue alongside it.

## 5. Pilot design (proposed)

- **Groups:** randomly split eligible, opted-in employees into a targeted group (model-selected outreach) and a control group (standard communication).
- **Length:** one quarter.
- **Measures:**

| KPI | Definition | Proposed success target |
|---|---|---|
| EAP sign-up rate | Sign-ups ÷ people messaged | Higher in the targeted group than in control |
| Time to first EAP contact | Days from message to first session | Shorter than control |
| Opt-out rate | Opt-outs ÷ people messaged | Under an agreed ceiling, set with clinical advisors |
| Complaints | Complaints about the outreach | None unresolved |

## 6. Risks

- **Model limits:** built on a 3,000-row sample of a national survey, not on the provider's own population. It must be re-validated before use.
- **Sensitive topic:** a poorly worded message could cause harm or distrust. Clinical review of wording (OR-6) is required.
- **Fairness:** check sign-up and opt-out rates by age, sex and region during the pilot.

Data: CDC Behavioral Risk Factor Surveillance System, 2023 public-use file.
