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

## Hypotheses

**H1. Income & Default Risk:** Applicants with lower annual income (AMT_INCOME_TOTAL) are more likely to default.

**H2. Age & Default Risk Younger:** applicants(DAYS_BIRTH) have a higher probability of default than older applicants.

**H3. Loan History & Default Risk:** Applicants with a higher number of refused or canceled past applications (PREV_NAME_CONTRACT_STATUS) are more likely to default.

**H4. Credit Bureau Debt Burden:** Applicants with multiple active loans and higher total debt in external bureaus (BUREAU_AMT_CREDIT_SUM_DEBT) are more likely to default.

**H5. External Credit Scores:**
Lower values in EXT_SOURCE_1/2/3 are associated with higher default risk.

## Research Questions

RQ 1. Do clients asking for much more credit than their income allows tend to default more?
(APP_AMT_INCOME_TOTAL, APP_AMT_CREDIT, PREV_AMT_APPLICATION)

RQ 2. Do clients with many refused or canceled past applications default more often now?
(PREV_NAME_CONTRACT_STATUS, PREV_CNT_PAYMENT)

RQ 3. Do clients with unstable jobs or short employment history default more often?
(APP_DAYS_EMPLOYED, APP_OCCUPATION_TYPE, APP_ORGANIZATION_TYPE)

RQ 4. Does having multiple active loans in external bureaus increase risk?
(BUREAU_CREDIT_ACTIVE, BUREAU_AMT_CREDIT_SUM_DEBT)

RQ 5. Do frequent changes in ID, phone, or address signal higher credit risk?
(APP_DAYS_ID_PUBLISH, APP_DAYS_LAST_PHONE_CHANGE, APP_DAYS_REGISTRATION)

RQ 6. Are heavy credit card users (high balances vs. credit limits) more likely to default?
(CCB_AMT_BALANCE, CCB_AMT_CREDIT_LIMIT_ACTUAL, CCB_AMT_DRAWINGS_CURRENT)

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

**5. Kolmogorov–Smirnov (KS) statistic**

Common in credit risk; measures separation between the distributions of scores for the two classes.