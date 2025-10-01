# DS.v2.5.3.4.1

# **Credit Risk Modeling: Demographics, Finances, and Past Behavior**

## Background

Many people can’t get regular loans because they have little or no credit history. This makes them more likely to face unfair lending practices and financial exclusion.

Home Credit Group wants to change this by giving more people—especially those without access to banks—a fair chance to borrow. They aim to make borrowing safe and positive by using many types of information, like phone usage and spending history, to understand a person’s ability to repay.

Home Credit already uses statistics and machine learning to make these predictions, but they are asking the data science community to help improve their models. Better predictions will make sure that trustworthy clients are not turned away, and that loans are given in the right amount, with fair terms and schedules that help people succeed.

## Problem

Many potential Home Credit customers have limited or no formal credit history, making it difficult to accurately assess their likelihood of default using traditional credit scoring methods.

## Goal

Estimate, based on a person’s demographic profile, financial situation, and past credit behavior, how likely they are to fail to repay a loan.

## Hypotheses Approval

- H1 **Approved.** Applicants with lower annual income (AMT_INCOME_TOTAL) are more likely to default. 

- H2 **Approved**. Applicants(DAYS_BIRTH) have a higher probability of default than older applicants.

- H3 **Approved**. Applicants with a higher number of refused or canceled past applications (PREV_NAME_CONTRACT_STATUS) are more likely to default. 

- H4 **Partly Approved**. Applicants with multiple active loans (BUREAU_CREDIT_ACTIVE_Active) and higher total debt in external bureaus (BUREAU_AMT_CREDIT_SUM_DEBT) are more likely to default. The “multiple active loans” part of H4 is clearly supported.
The “higher debt” part is not supported — debt amount itself doesn’t add much once you adjust for active loans. 

- H5 **Strongly Approved**. Lower values in EXT_SOURCE_1/2/3 are associated with higher default risk. 

## Research Questions Answered

**RQ 1. Do clients asking for much more credit than their income allows tend to default more?**
Yes, clients asking for disproportionately high credit relative to income default more (APP_AMT_CREDIT, APP_AMT_INCOME_TOTAL).

**RQ2: Do clients with many refused or canceled past applications default more often?**
Yes, defaults rise strongly with more past refusals. (PREV_NAME_CONTRACT_STATUS_Refused);

**RQ 3. Do clients with unstable jobs or short employment history default more often?**

- APP_OCCUPATION_TYPE: Laborers and sales staff default more than managers or core staff.

- APP_ORGANIZATION_TYPE: Self-employed and “Other” categories show higher default risk than stable sectors (medicine, business entities).
This supports the idea that job stability is linked to lower default risk.

- Employment stability: Yes, unstable/shorter employment increases default (APP_DAYS_EMPLOYED_YEARS).

**RQ4: Does having multiple active loans in external bureaus increase risk?**  Yes, active loans raise risk, while closed loans reduce it. (BUREAU_CREDIT_ACTIVE_Active), (BUREAU_CREDIT_ACTIVE)

**RQ 5.  Do frequent changes in ID, phone, or address signal higher credit risk?:** frequent or recent changes in ID, phone, or address are indeed associated with higher credit risk, suggesting that data recency is a meaningful predictor of default.

**RQ 6. Are heavy credit card users (high balances vs. credit limits) more likely to default?:** Yes. Both higher utilization (carrying high balances relative to limit) and higher spend intensity (drawing large amounts relative to limit) are strongly associated with higher default risk.

## Evaluation Metrics

**ROC-AUC score.**

## Secondary Evaluation Metrics

**1. Precision & Recall**

Precision: How many predicted defaulters are actually defaulters.

Recall: How many actual defaulters were correctly predicted.

**2. F1-score**

Harmonic mean of precision and recall — balances false positives & false negatives.

**3. PR AUC**

Especially relevant for imbalanced datasets where the positive class (TARGET=1) is rare.

**4. Brier Score**

Measures accuracy of predicted probabilities, not just classification.

## Top Predictors

1. **External source scores** (EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3) – by far the most powerful predictors. Low values consistently signal higher risk.

2. Other important predictive features:

    - DAYS_EMPLOYED_YEARS – shorter employment history increases default risk.

    - APP_DAYS_BIRTH_YEARS – younger applicants are more likely to default.

    - goods_to_credit ratio – higher ratios (large purchases compared to credit amount) correlate with higher risk.

    - APP_NAME_EDUCATION_TYPE_higher_education – lower education levels are associated with greater default probability.

    - annuity_to_credit ratio – heavier annuity burdens relative to credit raise risk.

    - Gender (male) – men show slightly higher likelihood of default.

    - POS_RECORDS_COUNT – more active POS (point-of-sale) records increase risk.

    - PREV_NAME_CONTRACT_STATUS_Refused – a history of refused applications is a strong signal of future default.

## Typical high-risk customer profile

A likely defaulter is someone with low external source scores, who is male, younger, and has limited employment history. They often exhibit higher debt-to-income or goods-to-credit ratios, may have lower education, and a track record of refused or multiple credit applications.

## Created Features

1. Credit-to-income, compares the loan size to the person’s yearly income. (credit_to_income = APP_AMT_CREDIT / APP_AMT_INCOME_TOTAL)

2. Annuity-to-income, measures how much of someone’s income goes into monthly repayments. (annuity_to_income = APP_AMT_ANNUITY / APP_AMT_INCOME_TOTAL)

3. Annuity-to-credit, shows the repayment size relative to the total loan. (annuity_to_credit = APP_AMT_ANNUITY​/APP_AMT_CREDIT)

4. Goods-to-credit, checks if the loan matches the value of goods bought. (goods_to_credit = APP_AMT_GOODS_PRICE / APP_AMT_CREDIT​)

5. Income-per-person, adjusts income by household size. (income_per_person = APP_AMT_INCOME_TOTAL / APP_CNT_FAM_MEMBERS)

6. PREV_APPROVED_SHARE = Approved_COUNT / PREV_RECORDS_COUNT
Historic approval rate.

7. PREV_REFUSED_SHARE = Refused_COUNT / PREV_RECORDS_COUNT
Historic denial rate.

8. PREV_AMT_CREDIT_MEAN_SAFE = PREV_AMT_CREDIT_SUM / PREV_RECORDS_COUNT
Typical prior credit size (safe divide).

9. BUREAU_ACTIVE_SHARE = Active_COUNT / BUREAU_RECORDS_COUNT
Share of active loans.

10. BUREAU_DEBT_TO_CREDIT_SUM = BUREAU_AMT_DEBT_SUM_TOTAL / BUREAU_AMT_CREDIT_SUM_SUM
Utilization across bureau.

11. POS_ACTIVE_SHARE = POS_STATUS_Active_COUNT / POS_RECORDS_COUNT
Ongoing exposure.

12. CCB_UTIL_MEAN = CCB_AMT_BALANCE_MEAN / CCB_AMT_CREDIT_LIMIT_ACTUAL_MEAN
Average utilization.

13. CCB_PAYMENTS_TO_MINPAY = CCB_AMT_PAYMENT_TOTAL_CURRENT_SUM / CCB_AMT_INST_MIN_REGULARITY_SUM
Ability to meet minimums.

14. INS_PAYMENT_RATIO = INS_AMT_PAYMENT_SUM / INS_AMT_INSTALMENT_SUM
Overall repayment performance.

15. INS_LATE_DAYS_MAX = max(0, INS_DAYS_ENTRY_PAYMENT_MAX − INS_DAYS_INSTALMENT_MAX)
Worst lateness (days).

## Trained Models

- Logistic Regression

- Random Forest

- XGB

- LGBM

- CatBoost

- Soft Vote Ensemble Model (XGB/LGBM/CatBoost)

- Stacked Ensemble Model (LR/XGB/LGBM/CatBoost)

## Best Model

Soft Vote Ensemble Model (XGB/LGBM/CatBoost) with tuned weights (0.3 XGB, 0.2 LGBM, 0.5 CB) achieved highest score of AUC ROC of around 0.8 surpassing all other models.

## License 

This project is licensed under the MIT License.

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
