# Lending Operations Retrieval Fixture

## Approval Authority
BR-201: Only loan officers may approve applications. Administrators manage accounts but cannot approve loans.

## Repayment Calculation
BR-202: Monthly repayment uses the principal amount, fixed annual interest rate and number of installments.

## Applicant Eligibility
BR-203: Applicants must be at least 18 years old and have verified employment before receiving credit.

## Technology Constraint
CON-201: The service must use Python 3.11 for the API runtime.

## Audit Trail
NFR-201: The platform must retain immutable audit logs for seven years.
